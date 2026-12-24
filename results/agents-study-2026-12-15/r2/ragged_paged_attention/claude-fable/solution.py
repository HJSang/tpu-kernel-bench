"""Ragged paged attention for TPU v7x.

Decode shapes (one query per sequence, 8 query heads, bf16) run in a custom Pallas kernel:
one grid step, an in-kernel loop over sequences with double-buffered page DMAs that fetch
only the valid pages, and an 8-row attention per sequence (the upstream kernel computes a
32-query block per sequence). Everything else keeps the upstream kernel's path with the block
sizes it picks on v7x.
"""
import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas.ops.tpu.ragged_paged_attention import kernel as upstream

MASK_VALUE = -0.7 * float(jnp.finfo(jnp.float32).max)


def decode_kernel(
    kv_lens_ref,  # SMEM i32[num_seqs]
    page_indices_ref,  # SMEM i32[num_seqs, pages_per_seq]
    q_ref,  # [num_seqs, num_q_heads, head_dim]
    kv_pages_hbm_ref,  # [total_pages, page_size, num_combined_kv_heads, head_dim]
    o_ref,  # [num_seqs, num_q_heads, head_dim]
    kv_bufs,  # [2, pages_per_seq, page_size, num_combined_kv_heads, head_dim]
    sems,  # DMA [2]
    *,
    sm_scale,
    packed_load,
):
    num_seqs, num_q_heads, head_dim = q_ref.shape
    _, pages_per_seq, page_size, num_combined, _ = kv_bufs.shape
    num_kv_heads = num_combined // 2
    group = num_q_heads // num_kv_heads
    cap = pages_per_seq * page_size

    def page_copies(seq_idx, buf_idx):
        num_pages = pl.cdiv(kv_lens_ref[seq_idx], page_size)
        vmem_buf = kv_bufs.at[buf_idx]
        sem = sems.at[buf_idx]
        copies = [
            pltpu.make_async_copy(
                kv_pages_hbm_ref.at[page_indices_ref[seq_idx, i]], vmem_buf.at[i], sem
            )
            for i in range(pages_per_seq)
        ]
        return num_pages, copies

    def start_copies(seq_idx, buf_idx):
        num_pages, copies = page_copies(seq_idx, buf_idx)
        for i, copy in enumerate(copies):
            pl.when(i < num_pages)(copy.start)

    def wait_copies(seq_idx, buf_idx):
        num_pages, copies = page_copies(seq_idx, buf_idx)
        for i, copy in enumerate(copies):
            pl.when(i < num_pages)(copy.wait)

    start_copies(0, 0)

    def body(seq_idx, carry):
        buf_idx = lax.rem(seq_idx, 2)

        @pl.when(seq_idx + 1 < num_seqs)
        def prefetch_next():
            start_copies(seq_idx + 1, 1 - buf_idx)

        wait_copies(seq_idx, buf_idx)
        kv_len = kv_lens_ref[seq_idx]
        # Rows are (position, combined head); as uint32 each row packs K (low half)
        # and V (high half) of one KV head at one position.
        if packed_load:
            b_ref = (
                kv_bufs.at[buf_idx]
                .reshape(cap * num_combined, head_dim)
                .bitcast(jnp.uint32)
            )
        else:  # interpret mode has no ref reshape/bitcast: same values, plain loads
            kv = kv_bufs[buf_idx].reshape(cap, num_combined, head_dim)
        q = q_ref[seq_idx]  # [num_q_heads, head_dim]
        qk_row_ids = lax.broadcasted_iota(jnp.int32, (num_q_heads, cap), 0)
        qk_col_ids = lax.broadcasted_iota(jnp.int32, (num_q_heads, cap), 1)
        out_row_ids = lax.broadcasted_iota(jnp.int32, (num_q_heads, head_dim), 0)

        qk = None
        v_list = []
        for g in range(num_kv_heads):
            if packed_load:
                b = b_ref[g::num_kv_heads, :]  # [cap, head_dim] uint32
                # Pages past the valid ones were not fetched: zero them (and the tail
                # of the last page) so stale buffer contents never reach a contraction.
                valid = lax.broadcasted_iota(jnp.int32, b.shape, 0) < kv_len
                b = jnp.where(valid, b, jnp.zeros_like(b))
                k = pltpu.bitcast(b << 16, jnp.float32).astype(jnp.bfloat16)
                v = pltpu.bitcast(b & jnp.uint32(0xFFFF0000), jnp.float32).astype(
                    jnp.bfloat16
                )
            else:
                valid = lax.broadcasted_iota(jnp.int32, (cap, head_dim), 0) < kv_len
                k = jnp.where(valid, kv[:, 2 * g, :], jnp.zeros((), kv.dtype))
                v = jnp.where(valid, kv[:, 2 * g + 1, :], jnp.zeros((), kv.dtype))
            v_list.append(v)
            qk_g = jnp.einsum("nd,md->nm", q, k, preferred_element_type=jnp.float32)
            if qk is None:
                qk = qk_g
            else:
                qk = jnp.where(qk_row_ids >= g * group, qk_g, qk)

        # The single query is the last position: it attends keys [0, kv_len).
        qk = jnp.where(qk_col_ids < kv_len, qk * sm_scale, MASK_VALUE)
        m = jnp.max(qk, axis=1, keepdims=True)
        p = jnp.exp(qk - m)
        l = jnp.sum(p, axis=1, keepdims=True)
        out = None
        for g in range(num_kv_heads):
            out_g = jnp.dot(p, v_list[g], preferred_element_type=jnp.float32)
            if out is None:
                out = out_g
            else:
                out = jnp.where(out_row_ids >= g * group, out_g, out)
        out = out / l
        o_ref[seq_idx] = out.astype(o_ref.dtype)
        return carry

    lax.fori_loop(0, num_seqs, body, 0)


def decode_attention(q, kv_pages, kv_lens, page_indices, interpret):
    num_seqs, num_q_heads, head_dim = q.shape
    _, page_size, num_combined, _ = kv_pages.shape
    pages_per_seq = page_indices.shape[1]

    def q_index_map(i, *_):
        return (0, 0, 0)

    q_spec = pl.BlockSpec((num_seqs, num_q_heads, head_dim), q_index_map)
    kwargs = {}
    if interpret:
        kwargs["interpret"] = pltpu.InterpretParams()
    call = pl.pallas_call(
        functools.partial(
            decode_kernel, sm_scale=head_dim ** -0.5, packed_load=not interpret
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            in_specs=[q_spec, pl.BlockSpec(memory_space=pl.ANY)],
            out_specs=q_spec,
            grid=(1,),
            scratch_shapes=[
                pltpu.VMEM(
                    (2, pages_per_seq, page_size, num_combined, head_dim),
                    kv_pages.dtype,
                ),
                pltpu.SemaphoreType.DMA((2,)),
            ],
        ),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",)),
        out_shape=jax.ShapeDtypeStruct(q.shape, q.dtype),
        name="ragged_paged_decode_kernel",
        **kwargs,
    )
    return call(kv_lens, page_indices, q, kv_pages)


def upstream_attention(q, kv_pages, kv_lens, page_indices, cu_q_lens, num_seqs):
    # The block sizes the upstream lookup returns on TPU v7x (no tuned entry: 128 pages
    # and 32 queries, clamped), passed explicitly so the program is the shipped one.
    return upstream.ragged_paged_attention(
        q,
        kv_pages,
        kv_lens,
        page_indices,
        cu_q_lens,
        num_seqs,
        sm_scale=q.shape[-1] ** -0.5,
        num_kv_pages_per_block=min(page_indices.shape[1], 128),
        num_queries_per_block=min(q.shape[0], 32),
    )


def xla_attention(q, kv_pages, kv_lens, page_indices, cu_q_lens):
    """Plain JAX path, used only off the TPU for shapes the decode kernel does not take."""
    num_tokens, num_q_heads, head_dim = q.shape
    _, page_size, num_combined, _ = kv_pages.shape
    num_kv_heads = num_combined // 2
    group = num_q_heads // num_kv_heads
    max_kv_len = page_indices.shape[1] * page_size
    paged = kv_pages[page_indices]
    k = paged[:, :, :, 0::2, :].reshape(-1, max_kv_len, num_kv_heads, head_dim)
    v = paged[:, :, :, 1::2, :].reshape(-1, max_kv_len, num_kv_heads, head_dim)
    token_ids = jnp.arange(num_tokens, dtype=jnp.int32)
    seq_for_q = jnp.sum(
        token_ids[:, None] >= cu_q_lens[:-1][None, :], axis=1, dtype=jnp.int32
    ) - 1
    q_start = cu_q_lens[seq_for_q]
    q_len = cu_q_lens[seq_for_q + 1] - q_start
    absolute_q_pos = kv_lens[seq_for_q] - q_len + token_ids - q_start
    q_grouped = q.reshape(num_tokens, num_kv_heads, group, head_dim)
    k_for_q = k[seq_for_q].transpose(0, 2, 1, 3)
    v_for_q = v[seq_for_q].transpose(0, 2, 1, 3)
    logits = jnp.einsum(
        "tkgd,tkld->tkgl", q_grouped, k_for_q, preferred_element_type=jnp.float32
    ) * (head_dim ** -0.5)
    kv_pos = jnp.arange(max_kv_len, dtype=jnp.int32)
    masked = kv_pos[None, None, None, :] > absolute_q_pos[:, None, None, None]
    logits = jnp.where(masked, jnp.asarray(MASK_VALUE, logits.dtype), logits)
    weights = jax.nn.softmax(logits, axis=-1)
    out = jnp.einsum(
        "tkgl,tkld->tkgd", weights, v_for_q.astype(jnp.float32),
        preferred_element_type=jnp.float32,
    )
    return out.reshape(num_tokens, num_q_heads, head_dim).astype(q.dtype)


def run(q, kv_pages, kv_lens, page_indices, cu_q_lens, num_seqs):
    num_tokens, num_q_heads, head_dim = q.shape
    _, page_size, num_combined, _ = kv_pages.shape
    max_num_seqs = page_indices.shape[0]
    on_tpu = jax.default_backend() == "tpu"
    # The contract fixes every sequence active and q exactly filled, so equal token and
    # sequence counts mean one query per sequence (token i belongs to sequence i).
    is_decode = num_tokens == max_num_seqs
    bf16 = q.dtype == jnp.bfloat16 and kv_pages.dtype == jnp.bfloat16
    fully_tiled = (
        num_q_heads == 8
        and head_dim == 128
        and num_combined in (2, 4)
        and (page_size * num_combined) % 16 == 0
    )
    if is_decode and bf16 and (fully_tiled or not on_tpu):
        return decode_attention(q, kv_pages, kv_lens, page_indices, interpret=not on_tpu)
    if on_tpu:
        return upstream_attention(q, kv_pages, kv_lens, page_indices, cu_q_lens, num_seqs)
    return xla_attention(q, kv_pages, kv_lens, page_indices, cu_q_lens)

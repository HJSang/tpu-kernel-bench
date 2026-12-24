"""Ragged paged attention for TPU v7x: one Pallas kernel that walks the sequences.

Per sequence it DMAs only the KV pages that sequence needs (rounded up to a 2-page chunk),
prefetching the next sequences while the current one is computed, and runs an online softmax
over 128-token KV chunks.  A decode sequence (one query) uses an 8-row path; longer query
runs use a 32-token query block.  Both KV heads of a chunk share one matmul: the K rows of
both heads are the matmul columns and the columns of the other head are masked.
"""
import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

MASK_VALUE = -0.7 * float(jnp.finfo(jnp.float32).max)


def xla_run(q, kv_pages, kv_lens, page_indices, cu_q_lens):
    """Plain JAX path (float32 throughout) for shapes the kernel is not built for."""
    num_tokens, num_q_heads, head_dim = q.shape
    _, page_size, num_combined_kv_heads, _ = kv_pages.shape
    num_kv_heads = num_combined_kv_heads // 2
    group = num_q_heads // num_kv_heads
    num_seqs, pages_per_seq = page_indices.shape
    max_kv_len = pages_per_seq * page_size

    paged = kv_pages[page_indices].astype(jnp.float32)
    k = paged[:, :, :, 0::2, :].reshape(num_seqs, max_kv_len, num_kv_heads, head_dim)
    v = paged[:, :, :, 1::2, :].reshape(num_seqs, max_kv_len, num_kv_heads, head_dim)
    token_ids = jnp.arange(num_tokens, dtype=jnp.int32)
    seq_for_q = jnp.sum(
        token_ids[:, None] >= cu_q_lens[:-1][None, :], axis=1, dtype=jnp.int32
    ) - 1
    q_start = cu_q_lens[seq_for_q]
    q_len = cu_q_lens[seq_for_q + 1] - q_start
    abs_q_pos = kv_lens[seq_for_q] - q_len + (token_ids - q_start)
    qg = q.astype(jnp.float32).reshape(num_tokens, num_kv_heads, group, head_dim)
    k_for_q = k[seq_for_q].transpose(0, 2, 1, 3)
    v_for_q = v[seq_for_q].transpose(0, 2, 1, 3)
    logits = jnp.einsum("tkgd,tkld->tkgl", qg, k_for_q) * (head_dim ** -0.5)
    kv_pos = jnp.arange(max_kv_len, dtype=jnp.int32)
    masked = kv_pos[None, None, None, :] > abs_q_pos[:, None, None, None]
    logits = jnp.where(masked, jnp.float32(MASK_VALUE), logits)
    weights = jax.nn.softmax(logits, axis=-1)
    out = jnp.einsum("tkgl,tkld->tkgd", weights, v_for_q)
    return out.reshape(num_tokens, num_q_heads, head_dim).astype(q.dtype)


def rpa_kernel(
    # scalar prefetch
    kv_lens_ref,  # [S]
    page_indices_ref,  # [S, pages_per_seq]
    cu_q_lens_ref,  # [S + 1]
    num_seqs_ref,  # [1]
    # inputs / output
    q_ref,  # [T, H, D] VMEM
    kv_hbm_ref,  # [pages, page_size, CH, D] HBM
    o_ref,  # [T, H, D] VMEM
    # scratch
    kv_bufs,  # [nslot * chunks_per_seq, CP, page_size, CH, D]
    sems,  # DMA [nslot]
    m1_ref, l1_ref, a1_ref,  # [H, D] f32: decode state
    mg_ref, lg_ref, ag_ref,  # [QB * H, D] f32: query-block state
    *,
    nslot,
    chunk_pages,
    q_blk,
    sm_scale,
    on_tpu,
):
    num_tokens, num_heads, head_dim = q_ref.shape
    _, _, page_size, num_comb, _ = kv_bufs.shape
    num_kv_heads = num_comb // 2
    group = num_heads // num_kv_heads
    chunks_per_seq = kv_bufs.shape[0] // nslot
    chunk_tokens = chunk_pages * page_size
    lanes = chunk_tokens * num_kv_heads
    lookahead = nslot - 1
    num_seqs = num_seqs_ref[0]
    zero = jnp.int32(0)

    def kv_copies(seq, start):
        """Start (or wait for) the page copies of one sequence into its buffer slot."""
        slot = lax.rem(seq, nslot)
        kv_len = kv_lens_ref[seq]
        n_chunks = lax.div(kv_len + (chunk_tokens - 1), chunk_tokens)
        n_pages = lax.div(kv_len + (page_size - 1), page_size)

        def body(c):
            for i in range(chunk_pages):
                page = c * chunk_pages + i
                # A page past the sequence's end only fills the chunk: re-read page 0.
                page = lax.select(page < n_pages, page, 0)
                copy = pltpu.make_async_copy(
                    kv_hbm_ref.at[page_indices_ref[seq, page]],
                    kv_bufs.at[slot * chunks_per_seq + c].at[i],
                    sems.at[slot],
                )
                if start:
                    copy.start()
                else:
                    copy.wait()
            return c + 1

        lax.while_loop(lambda c: c < n_chunks, body, zero)

    def attend(seq, t0, qb, m_ref, l_ref, a_ref):
        """Attention of query tokens [t0, t0 + qb) against sequence `seq`: [qb * H, D] f32."""
        rows = qb * num_heads
        q_start = cu_q_lens_ref[seq]
        q_len = cu_q_lens_ref[seq + 1] - q_start
        kv_len = kv_lens_ref[seq]
        slot = lax.rem(seq, nslot)
        n_chunks = lax.div(kv_len + (chunk_tokens - 1), chunk_tokens)
        # Row r is token t0 + r // H and may see keys 0 .. limit0 + r // H.
        limit0 = kv_len - q_len + t0 - q_start

        m_ref[...] = jnp.full(m_ref.shape, MASK_VALUE, jnp.float32)
        l_ref[...] = jnp.zeros(l_ref.shape, jnp.float32)
        a_ref[...] = jnp.zeros(a_ref.shape, jnp.float32)

        def body(c):
            q = q_ref[pl.ds(t0, qb), :, :].reshape(rows, head_dim)
            # uint32 view: row = token * num_kv_heads + kv_head, K in the low half, V in the high.
            buf = kv_bufs.at[slot * chunks_per_seq + c]
            if on_tpu:
                b = buf.reshape(
                    chunk_pages * page_size * num_comb, head_dim
                ).bitcast(jnp.uint32)[...]
            else:  # the interpreter has no reshaped/bitcast ref views
                b = pltpu.bitcast(
                    buf[...].reshape(chunk_pages * page_size * num_comb, head_dim),
                    jnp.uint32,
                )
            k = pltpu.bitcast(b << 16, jnp.float32).astype(jnp.bfloat16)
            v = pltpu.bitcast(b & jnp.uint32(0xFFFF0000), jnp.float32).astype(jnp.bfloat16)

            qk = jnp.einsum("nd,md->nm", q, k, preferred_element_type=jnp.float32) * sm_scale

            row = lax.broadcasted_iota(jnp.int32, (rows, lanes), 0)
            lane = lax.broadcasted_iota(jnp.int32, (rows, lanes), 1)
            if qb == 1:
                head = row
                lane_end = (limit0 + 1 - c * chunk_tokens) * num_kv_heads
            else:
                head = row & (num_heads - 1)
                lane_end = (limit0 + 1 - c * chunk_tokens + row // num_heads) * num_kv_heads
            valid = lane < lane_end
            if num_kv_heads > 1:
                valid = jnp.logical_and(
                    valid, (lane & (num_kv_heads - 1)) == head // group
                )
            qk = jnp.where(valid, qk, MASK_VALUE)

            m_curr = jnp.max(qk, axis=1, keepdims=True)
            s_curr = jnp.exp(qk - m_curr)
            l_curr = jnp.sum(s_curr, axis=1, keepdims=True)
            pv = jnp.dot(
                s_curr.astype(jnp.bfloat16), v, preferred_element_type=jnp.float32
            )

            state_shape = m_ref.shape
            m_curr = jnp.broadcast_to(m_curr, state_shape)
            l_curr = jnp.broadcast_to(l_curr, state_shape)
            m_prev = m_ref[...]
            m_next = jnp.maximum(m_prev, m_curr)
            alpha = jnp.exp(m_prev - m_next)
            beta = jnp.exp(m_curr - m_next)
            m_ref[...] = m_next
            l_ref[...] = alpha * l_ref[...] + beta * l_curr
            a_ref[...] = alpha * a_ref[...] + beta * pv
            return c + 1

        lax.while_loop(lambda c: c < n_chunks, body, zero)
        return a_ref[...] / l_ref[...]

    for s0 in range(lookahead):
        @pl.when(s0 < num_seqs)
        def _():
            kv_copies(jnp.int32(s0), True)

    def seq_body(seq):
        @pl.when(seq + lookahead < num_seqs)
        def _():
            kv_copies(seq + lookahead, True)

        kv_copies(seq, False)
        q_start = cu_q_lens_ref[seq]
        q_end = cu_q_lens_ref[seq + 1]
        q_len = q_end - q_start

        @pl.when(q_len == 1)
        def _():
            out = attend(seq, q_start, 1, m1_ref, l1_ref, a1_ref)
            o_ref[pl.ds(q_start, 1), :, :] = out.astype(o_ref.dtype).reshape(
                1, num_heads, head_dim
            )

        @pl.when(q_len != 1)
        def _():
            def q_body(i):
                lo = q_start + i * q_blk
                hi = jnp.minimum(lo + q_blk, q_end)
                t0 = jnp.minimum(lo, num_tokens - q_blk)
                out = attend(seq, t0, q_blk, mg_ref, lg_ref, ag_ref)
                out = out.reshape(q_blk, num_heads, head_dim)
                old = o_ref[pl.ds(t0, q_blk), :, :].astype(jnp.float32)
                tok = t0 + lax.broadcasted_iota(
                    jnp.int32, (q_blk, num_heads, head_dim), 0
                )
                keep = jnp.logical_and(tok >= lo, tok < hi)
                o_ref[pl.ds(t0, q_blk), :, :] = jnp.where(keep, out, old).astype(
                    o_ref.dtype
                )
                return i + 1

            lax.while_loop(lambda i: q_start + i * q_blk < q_end, q_body, zero)

        return seq + 1

    lax.while_loop(lambda seq: seq < num_seqs, seq_body, zero)


def pallas_run(q, kv_pages, kv_lens, page_indices, cu_q_lens, num_seqs):
    num_tokens, num_heads, head_dim = q.shape
    _, page_size, num_comb, _ = kv_pages.shape
    _, pages_per_seq = page_indices.shape
    chunk_pages = 2 if pages_per_seq % 2 == 0 else 1
    chunks_per_seq = pages_per_seq // chunk_pages
    # Keep at most 64 page copies in flight (what the upstream kernel does at 32 pages).
    nslot = max(2, min(4, 64 // pages_per_seq))
    q_blk = min(32, num_tokens)
    rows = q_blk * num_heads

    full = pl.BlockSpec((num_tokens, num_heads, head_dim), lambda i, *_: (0, 0, 0))
    scratch_shapes = [
        pltpu.VMEM(
            (nslot * chunks_per_seq, chunk_pages, page_size, num_comb, head_dim),
            kv_pages.dtype,
        ),
        pltpu.SemaphoreType.DMA((nslot,)),
        pltpu.VMEM((num_heads, head_dim), jnp.float32),
        pltpu.VMEM((num_heads, head_dim), jnp.float32),
        pltpu.VMEM((num_heads, head_dim), jnp.float32),
        pltpu.VMEM((rows, head_dim), jnp.float32),
        pltpu.VMEM((rows, head_dim), jnp.float32),
        pltpu.VMEM((rows, head_dim), jnp.float32),
    ]
    on_tpu = jax.default_backend() == "tpu"
    interpret = False if on_tpu else pltpu.InterpretParams()
    call = pl.pallas_call(
        functools.partial(
            rpa_kernel,
            nslot=nslot,
            chunk_pages=chunk_pages,
            q_blk=q_blk,
            sm_scale=head_dim ** -0.5,
            on_tpu=on_tpu,
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=4,
            in_specs=[full, pl.BlockSpec(memory_space=pl.ANY)],
            out_specs=full,
            grid=(1,),
            scratch_shapes=scratch_shapes,
        ),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",)),
        out_shape=jax.ShapeDtypeStruct(q.shape, q.dtype),
        interpret=interpret,
        name="ragged_paged_attention_chunked",
    )
    return call(kv_lens, page_indices, cu_q_lens, num_seqs, q, kv_pages)


def kernel_shapes_ok(q, kv_pages, page_indices):
    """The shapes the kernel is laid out for: full (8, 128) tiles everywhere."""
    _, num_heads, head_dim = q.shape
    _, page_size, num_comb, _ = kv_pages.shape
    return (
        q.dtype == jnp.bfloat16
        and kv_pages.dtype == jnp.bfloat16
        and head_dim == 128
        and num_heads == 8
        and num_comb == 4
        and page_size == 64
        and page_indices.shape[1] % 2 == 0
        and q.shape[0] >= 32
    )


def run(q, kv_pages, kv_lens, page_indices, cu_q_lens, num_seqs):
    if kernel_shapes_ok(q, kv_pages, page_indices):
        return pallas_run(q, kv_pages, kv_lens, page_indices, cu_q_lens, num_seqs)
    return xla_run(q, kv_pages, kv_lens, page_indices, cu_q_lens)

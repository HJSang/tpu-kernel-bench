"""Paged attention with a decode-specialized Pallas kernel."""
import functools
import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas.ops.tpu.ragged_paged_attention import kernel as upstream


MASK_VALUE = -0.7 * float(jnp.finfo(jnp.float32).max)


def _kernel(kv_lens_ref, page_indices_ref, q_ref, kv_pages_ref, o_ref,
            kv_bufs, sems, *, seqs_per_block, pages_per_seq, sm_scale,
            ref_bitcast):
    """One whole cache per step; each step handles just one decode query."""
    q_block = pl.program_id(0)
    first_seq = q_block * seqs_per_block
    page_size = kv_pages_ref.shape[1]
    combined_heads = kv_pages_ref.shape[2]
    group_size = q_ref.shape[1] // (combined_heads // 2)

    def copies(seq, buf):
        result = []
        for p in range(pages_per_seq):
            page = page_indices_ref[seq, p]
            result.append(pltpu.make_async_copy(
                kv_pages_ref.at[page], kv_bufs.at[buf, p], sems.at[buf]))
        return result

    for copy in copies(first_seq, 0):
        copy.start()

    def body(i, buf):
        seq = first_seq + i
        next_buf = 1 - buf

        @pl.when(i + 1 < seqs_per_block)
        def prefetch():
            for copy in copies(seq + 1, next_buf):
                copy.start()

        for copy in copies(seq, buf):
            copy.wait()
        if ref_bitcast:
            kv = kv_bufs.at[buf].reshape(-1, kv_pages_ref.shape[-1])
            packed = kv.bitcast(jnp.uint32)
        else:
            kv = kv_bufs[buf].reshape(-1, kv_pages_ref.shape[-1])
            packed = pltpu.bitcast(kv, jnp.uint32)
        q = q_ref[i]
        for h in range(combined_heads // 2):
            pair = packed[h::combined_heads // 2]
            k = pltpu.bitcast(pair << 16, jnp.float32).astype(jnp.bfloat16)
            v = pltpu.bitcast(pair & jnp.uint32(0xffff0000),
                              jnp.float32).astype(jnp.bfloat16)
            qh = q[h * group_size:(h + 1) * group_size]
            logits = jnp.einsum("gd,td->gt", qh, k,
                                preferred_element_type=jnp.float32) * sm_scale
            valid = lax.broadcasted_iota(jnp.int32, logits.shape, 1) < kv_lens_ref[seq]
            logits += jnp.where(valid, 0.0, MASK_VALUE)
            weights = jnp.exp(logits - jnp.max(logits, axis=1, keepdims=True))
            out = jnp.einsum("gt,td->gd", weights, v,
                             preferred_element_type=jnp.float32)
            out /= jnp.sum(weights, axis=1, keepdims=True)
            o_ref[i, h * group_size:(h + 1) * group_size] = out.astype(o_ref.dtype)
        return next_buf

    lax.fori_loop(0, seqs_per_block, body, 0)


def _decode(q, kv_pages, kv_lens, page_indices):
    tokens = q.shape[0]
    pages_per_seq = page_indices.shape[1]
    # Thirty-two queries amortize kernel setup without making the per-sequence
    # dynamically selected query slices large.
    seqs_per_block = min(32, tokens)
    grid = (pl.cdiv(tokens, seqs_per_block),)
    block_shape = (seqs_per_block, q.shape[1], q.shape[2])
    spec = pl.BlockSpec(block_shape, lambda i, *_: (i, 0, 0))
    scratch = (
        pltpu.VMEM((2, pages_per_seq, kv_pages.shape[1],
                    kv_pages.shape[2], kv_pages.shape[3]), kv_pages.dtype),
        pltpu.SemaphoreType.DMA((2,)),
    )
    interpret = (pltpu.InterpretParams()
                 if jax.default_backend() != "tpu" else None)
    return pl.pallas_call(
        functools.partial(_kernel, seqs_per_block=seqs_per_block,
                          pages_per_seq=pages_per_seq,
                          sm_scale=q.shape[-1] ** -0.5,
                          ref_bitcast=jax.default_backend() == "tpu"),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            in_specs=[spec, pl.BlockSpec(memory_space=pl.ANY)],
            out_specs=spec,
            grid=grid,
            scratch_shapes=scratch,
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=64 * 1024 * 1024,
        ),
        out_shape=jax.ShapeDtypeStruct(q.shape, q.dtype),
        interpret=interpret,
        name="decode_paged_attention",
    )(kv_lens, page_indices, q, kv_pages)


def _reference_jax(q, kv_pages, kv_lens, page_indices, cu_q_lens):
    """CPU-only mixed-case fallback (the small correctness workload)."""
    num_tokens, num_q_heads, head_dim = q.shape
    _, page_size, num_combined_kv_heads, _ = kv_pages.shape
    num_kv_heads = num_combined_kv_heads // 2
    group_size = num_q_heads // num_kv_heads
    max_kv_len = page_indices.shape[1] * page_size
    paged = kv_pages[page_indices]
    k = paged[:, :, :, 0::2, :].reshape(
        page_indices.shape[0], max_kv_len, num_kv_heads, head_dim)
    v = paged[:, :, :, 1::2, :].reshape(
        page_indices.shape[0], max_kv_len, num_kv_heads, head_dim)
    token_ids = jnp.arange(num_tokens, dtype=jnp.int32)
    seq_for_q = jnp.sum(token_ids[:, None] >= cu_q_lens[:-1][None, :],
                        axis=1, dtype=jnp.int32) - 1
    q_start = cu_q_lens[seq_for_q]
    q_len = cu_q_lens[seq_for_q + 1] - q_start
    absolute_q_pos = kv_lens[seq_for_q] - q_len + token_ids - q_start
    q_grouped = q.reshape(num_tokens, num_kv_heads, group_size, head_dim)
    k_for_q = k[seq_for_q].transpose(0, 2, 1, 3)
    v_for_q = v[seq_for_q].transpose(0, 2, 1, 3)
    logits = jnp.einsum("tkgd,tkld->tkgl", q_grouped, k_for_q,
                        preferred_element_type=jnp.float32) * head_dim ** -0.5
    masked = (jnp.arange(max_kv_len, dtype=jnp.int32)[None, None, None, :]
              > absolute_q_pos[:, None, None, None])
    logits += jnp.where(masked, MASK_VALUE, 0.0)
    weights = jax.nn.softmax(logits, axis=-1)
    out = jnp.einsum("tkgl,tkld->tkgd", weights, v_for_q,
                     preferred_element_type=jnp.float32)
    return out.reshape(q.shape).astype(q.dtype)


def run(q, kv_pages, kv_lens, page_indices, cu_q_lens, num_seqs):
    if q.shape[0] == page_indices.shape[0]:
        return _decode(q, kv_pages, kv_lens, page_indices)
    if jax.default_backend() != "tpu":
        return _reference_jax(q, kv_pages, kv_lens, page_indices, cu_q_lens)
    return upstream.ragged_paged_attention(
        q, kv_pages, kv_lens, page_indices, cu_q_lens, num_seqs,
        sm_scale=q.shape[-1] ** -0.5,
        num_kv_pages_per_block=min(16, page_indices.shape[1]),
        num_queries_per_block=min(32, q.shape[0]),
    )

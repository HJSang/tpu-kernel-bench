"""Lightning Indexer forward for TPU v7x.

XLA: gather the key half of each page record once per page (page-table order), FP8->bf16 once per
page (not per token), per-token scale/visibility row.
Pallas kernel 1 (grid over sequences, inner loop over that sequence's tokens): bf16 MXU matmul
q[H,D] x keys[L,D]^T with f32 accumulation, ReLU, head weights, sum over heads -> one raw score
row per token.  Each sequence's key block is fetched exactly once.
Pallas kernel 2: scale + visibility mask, 16 argmax extractions on the dense [T, L] layout, then a
63-comparator sorting network on the 16 index columns (replaces XLA top_k and XLA sort).
"""

import functools

import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

TOP_K = 16


def _interpret():
    if jax.default_backend() != "tpu":
        return pltpu.InterpretParams()
    return False


def _oddeven_merge_sort_pairs(n):
    """Batcher odd-even merge sort comparators for n a power of two."""
    pairs = []
    p = 1
    while p < n:
        k = p
        while k >= 1:
            j = k % p
            while j <= n - 1 - k:
                for i in range(min(k, n - j - k)):
                    if (i + j) // (2 * p) == (i + j + k) // (2 * p):
                        pairs.append((i + j, i + j + k))
                j += 2 * k
            k //= 2
        p *= 2
    return pairs


_SORT_PAIRS = _oddeven_merge_sort_pairs(TOP_K)


def _score_kernel(cu_ref, q_ref, w_ref, k_ref, o_ref):
    # One grid step per sequence: its key block is fetched once; q, weights and the score rows
    # stay in VMEM, and the (dynamic) tokens of the sequence are looped over here.
    s = pl.program_id(0)
    num_tokens = q_ref.shape[0]
    start = jnp.clip(cu_ref[s], 0, num_tokens)
    end = jnp.clip(cu_ref[s + 1], 0, num_tokens)

    def body(t, carry):
        d = lax.dot_general(
            q_ref[t], k_ref[0],                       # [H, D] bf16, [L, D] bf16 (exact FP8)
            dimension_numbers=(((1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        )                                             # [H, L] f32
        r = jnp.maximum(d, 0.0) * w_ref[t]            # w: [H, 1]
        o_ref[t] = jnp.sum(r, axis=0, keepdims=True)  # [1, L]
        return carry

    lax.fori_loop(start, end, body, 0)


def _topk_kernel(raw_ref, sm_ref, lim_ref, o_ref):
    sm = sm_ref[...]
    lim = lim_ref[...]                      # [T, 1] number of visible positions
    neg_inf = jnp.float32(-jnp.inf)
    curr = jnp.where(sm >= 0.0, raw_ref[...] * sm, neg_inf)
    iota = lax.broadcasted_iota(jnp.int32, curr.shape, 1)
    cols = []
    for j in range(TOP_K):
        idx = lax.argmax(curr, axis=1, index_dtype=jnp.int32)
        idx2 = jnp.expand_dims(idx, 1)
        if j + 1 < TOP_K:
            curr = jnp.where(iota == idx2, neg_inf, curr)
        # Extraction j is a real winner iff more than j positions are visible.
        cols.append(jnp.where(lim > j, idx2, -1))
    for a, b in _SORT_PAIRS:
        lo = jnp.minimum(cols[a], cols[b])
        hi = jnp.maximum(cols[a], cols[b])
        cols[a], cols[b] = lo, hi
    o_ref[...] = jnp.concatenate(cols, axis=1)


def _token_meta(num_tokens, seq_lens, cu_q_lens):
    num_seqs = seq_lens.shape[0]
    token_ids = jnp.arange(num_tokens, dtype=jnp.int32)
    seq_raw = jnp.sum(
        (token_ids[:, None] >= cu_q_lens[None, 1:]).astype(jnp.int32), axis=1
    )
    valid = seq_raw < num_seqs
    seq = jnp.minimum(seq_raw, num_seqs - 1)
    start = cu_q_lens[seq]
    q_len = cu_q_lens[seq + 1] - start
    sl = seq_lens[seq]
    query_position = sl - q_len + token_ids - start
    limit = jnp.where(valid, jnp.minimum(sl, query_position + 1), 0)
    return seq.astype(jnp.int32), limit.astype(jnp.int32)


def _gather_pages(operand, idx, width):
    """operand [P, page, W] -> [len(idx), page, width] (first `width` of W)."""
    dnums = lax.GatherDimensionNumbers(
        offset_dims=(1, 2), collapsed_slice_dims=(0,), start_index_map=(0,)
    )
    return lax.gather(
        operand, idx[:, None], dnums,
        slice_sizes=(1, operand.shape[1], width),
        mode=lax.GatherScatterMode.PROMISE_IN_BOUNDS,
    )


def _run_xla(q, indexer_weights, cache_kv, seq_lens, page_indices, cu_q_lens):
    """Fallback for shapes the kernels do not cover (same math, plain XLA)."""
    num_tokens, _, head_dim = q.shape
    num_pages, page_groups, packing, width = cache_kv.shape
    page_size = page_groups * packing
    flat = cache_kv.reshape(num_pages, page_size, width)
    aligned_dim = ((head_dim + 127) // 128) * 128
    num_seqs = seq_lens.shape[0]
    pages_per_seq = page_indices.shape[0] // num_seqs
    max_kv_len = pages_per_seq * page_size
    seq, limit = _token_meta(num_tokens, seq_lens, cu_q_lens)
    table = page_indices[: num_seqs * pages_per_seq].reshape(num_seqs, pages_per_seq)
    keys = lax.bitcast_convert_type(
        flat[:, :, :head_dim], jnp.float8_e4m3fn
    ).astype(jnp.float32)
    keys = keys[table].reshape(num_seqs, max_kv_len, head_dim)
    scales = lax.bitcast_convert_type(
        flat[:, :, aligned_dim], jnp.float8_e8m0fnu
    ).astype(jnp.float32)
    scales = scales[table[seq]].reshape(num_tokens, max_kv_len)
    dots = jnp.einsum(
        "thd,tkd->thk", q.astype(jnp.float32), keys[seq],
        preferred_element_type=jnp.float32,
    )
    scores = (jnp.maximum(dots, 0.0) * indexer_weights[:, :, None]).sum(axis=1)
    scores = scores * scales
    pos = jnp.arange(max_kv_len, dtype=jnp.int32)
    scores = jnp.where(pos[None, :] < limit[:, None], scores, -jnp.inf)
    top_scores, top_indices = lax.top_k(scores, TOP_K)
    top_indices = jnp.where(jnp.isfinite(top_scores), top_indices, -1)
    return jnp.sort(top_indices.astype(jnp.int32), axis=-1)


def run(q, indexer_weights, cache_kv, seq_lens, page_indices, cu_q_lens,
        distribution):
    del distribution  # the reference ignores it
    num_tokens, num_heads, head_dim = q.shape
    num_pages, page_groups, packing, width = cache_kv.shape
    page_size = page_groups * packing
    num_seqs = seq_lens.shape[0]
    pages_per_seq = page_indices.shape[0] // num_seqs
    max_kv_len = pages_per_seq * page_size
    aligned_dim = ((head_dim + 127) // 128) * 128

    kernel_ok = (
        head_dim % 128 == 0
        and max_kv_len % 128 == 0
        and max_kv_len >= TOP_K
        and q.dtype == jnp.bfloat16
        and max_kv_len * head_dim * 2 <= 4 * 1024 * 1024
        and num_tokens * max_kv_len * 4 <= 1024 * 1024
        and cu_q_lens.shape[0] == num_seqs + 1
    )
    if not kernel_ok:
        return _run_xla(q, indexer_weights, cache_kv, seq_lens, page_indices,
                        cu_q_lens)

    interpret = _interpret()
    flat = cache_kv.reshape(num_pages, page_size, width)
    seq, limit = _token_meta(num_tokens, seq_lens, cu_q_lens)
    table = page_indices[: num_seqs * pages_per_seq]

    # Keys: gather the key bytes of each page in page-table order, FP8 -> bf16 once per page.
    keys_u8 = _gather_pages(flat, table, head_dim)
    keys = lax.bitcast_convert_type(keys_u8, jnp.float8_e4m3fn)
    keys = keys.astype(jnp.float32).astype(jnp.bfloat16)
    keys = keys.reshape(num_seqs, max_kv_len, head_dim)

    # Per-token scale row, with invisible positions marked by -1.
    scales = lax.bitcast_convert_type(
        flat[:, :, aligned_dim], jnp.float8_e8m0fnu
    ).astype(jnp.float32)                                   # [P, page]
    tok_pages = table.reshape(num_seqs, pages_per_seq)[seq]  # [T, pps]
    tok_scales = scales[tok_pages].reshape(num_tokens, max_kv_len)
    pos = jnp.arange(max_kv_len, dtype=jnp.int32)
    sm = jnp.where(pos[None, :] < limit[:, None], tok_scales, -1.0)

    w3 = indexer_weights.astype(jnp.float32).reshape(num_tokens, num_heads, 1)

    raw = pl.pallas_call(
        _score_kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(num_seqs,),
            in_specs=[
                pl.BlockSpec((num_tokens, num_heads, head_dim), lambda s, cu: (0, 0, 0)),
                pl.BlockSpec((num_tokens, num_heads, 1), lambda s, cu: (0, 0, 0)),
                pl.BlockSpec((1, max_kv_len, head_dim), lambda s, cu: (s, 0, 0)),
            ],
            out_specs=pl.BlockSpec((num_tokens, 1, max_kv_len), lambda s, cu: (0, 0, 0)),
        ),
        out_shape=jax.ShapeDtypeStruct((num_tokens, 1, max_kv_len), jnp.float32),
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=48 * 1024 * 1024),
        interpret=interpret,
    )(cu_q_lens.astype(jnp.int32), q, w3, keys)
    raw = raw.reshape(num_tokens, max_kv_len)

    return pl.pallas_call(
        _topk_kernel,
        out_shape=jax.ShapeDtypeStruct((num_tokens, TOP_K), jnp.int32),
        interpret=interpret,
    )(raw, sm, jnp.clip(limit, 0, max_kv_len).reshape(num_tokens, 1))

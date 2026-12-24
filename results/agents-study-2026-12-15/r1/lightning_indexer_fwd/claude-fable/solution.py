"""Lightning Indexer forward for TPU v7x.

Fast path (head_dim == 128, 4-packed uint8 pages, heads % 16 == 0): one XLA
gather puts the key bytes in logical order, then one Pallas kernel (grid over
sequences) dequantizes FP8 E4M3 -> bf16 with packed 16-bit SWAR integer ops,
scores every query token of the sequence on the MXU, and finally runs the
top-16 selection for all tokens in dense (8, 4096) tiles.

Other shapes take the plain XLA path.
"""

import functools

import jax
from jax import lax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

TOP_K = 16
_NEG_INF = float("-inf")


# ----------------------------------------------------------------------------
# Plain XLA path (used for shapes the kernel does not cover).
# ----------------------------------------------------------------------------
def _run_xla(q, indexer_weights, cache_kv, seq_lens, page_indices, cu_q_lens,
             distribution):
    head_dim = q.shape[-1]
    num_pages, page_groups, packing, width = cache_kv.shape
    page_size = page_groups * packing
    flat = cache_kv.reshape(num_pages, page_size, width)
    aligned_dim = ((head_dim + 127) // 128) * 128
    keys = lax.bitcast_convert_type(flat[:, :, :head_dim], jnp.float8_e4m3fn)
    scales = lax.bitcast_convert_type(
        flat[:, :, aligned_dim], jnp.float8_e8m0fnu
    ).astype(jnp.float32)
    num_seqs = seq_lens.shape[0]
    pages_per_seq = page_indices.shape[0] // num_seqs
    page_table = page_indices.reshape(num_seqs, pages_per_seq)
    max_kv_len = pages_per_seq * page_size
    token_ids = jnp.arange(q.shape[0], dtype=jnp.int32)
    seq_mask = token_ids[:, None] >= cu_q_lens[None, 1:]
    seq_mask = jnp.where(
        jnp.arange(num_seqs)[None, :] < distribution[2], seq_mask, False
    )
    seq_ids = jnp.sum(seq_mask, axis=1)

    def score_token(token):
        seq = seq_ids[token]
        seq_keys = keys[page_table[seq]].reshape(max_kv_len, head_dim)
        seq_scales = scales[page_table[seq]].reshape(max_kv_len)
        dots = jnp.einsum(
            "hd,kd->hk", q[token], seq_keys.astype(jnp.float32),
            preferred_element_type=jnp.float32,
        )
        scores = (
            jnp.maximum(dots, 0.0) * indexer_weights[token, :, None]
        ).sum(axis=0) * seq_scales
        q_len = cu_q_lens[seq + 1] - cu_q_lens[seq]
        query_position = seq_lens[seq] - q_len + token - cu_q_lens[seq]
        positions = jnp.arange(max_kv_len, dtype=jnp.int32)
        visible = (positions < seq_lens[seq]) & (positions <= query_position)
        return jnp.where(visible, scores, -jnp.inf)

    scores = jax.vmap(score_token)(token_ids)
    top_scores, top_indices = lax.top_k(scores, TOP_K)
    top_indices = jnp.where(jnp.isfinite(top_scores), top_indices, -1)
    return jnp.sort(top_indices.astype(jnp.int32), axis=-1)


# ----------------------------------------------------------------------------
# Pallas kernel.
# ----------------------------------------------------------------------------
_MAG_MASK = np.int32(0x07F007F0)    # 7 magnitude bits of each 16-bit field
_EXP_BIAS = np.int32(0x3C003C00)    # (127 - 7) << 7 in each field
_SIGN_MASK = np.int32(-2147450880)  # 0x80008000


def _fix_and_sign(mag_bits, sign_bits):
    """Packed bf16 bit patterns -> exact E4M3 values (incl. subnormals)."""
    n = pltpu.bitcast(mag_bits + _EXP_BIAS, jnp.bfloat16)  # (2R, 128) bf16
    # Naive decode n = 2^(e-7) * (1 + m/8).  For e == 0 the true value is
    # m * 2^-9 = 2n - 2^-6 (< n); for e >= 1, 2n - 2^-6 >= n.  All exact.
    t = jnp.minimum(n, (n + n) - 0.015625)
    return pltpu.bitcast(pltpu.bitcast(t, jnp.int32) | sign_bits, jnp.bfloat16)


def _kernel(cu_ref, sl_ref, keys_ref, scale_ref, pos_ref, q_ref, w_ref,
            out_ref, k_ref, scores_ref, *, num_seqs, num_tokens, num_groups,
            max_kv):
    s = pl.program_id(0)
    half = max_kv // 2
    num_chunks = max_kv // 128

    @pl.when(s == 0)
    def _():
        scores_ref[...] = jnp.full(scores_ref.shape, _NEG_INF, jnp.float32)

    # ---- FP8 E4M3 -> bf16 for this sequence's keys, two keys per 32-bit lane.
    # Output layout: rows [0, half) hold the even keys, [half, max_kv) the odd.
    for c in range(num_chunks):
        w = pltpu.bitcast(keys_ref[0, c * 128:(c + 1) * 128, :], jnp.int32)
        # low byte of each 16-bit field: keys 4g and 4g+2 (even keys, in order)
        mag_e = lax.shift_left(w, np.int32(4)) & _MAG_MASK
        sgn_e = lax.shift_left(w, np.int32(8)) & _SIGN_MASK
        k_ref[c * 64:(c + 1) * 64, :] = _fix_and_sign(mag_e, sgn_e)
        # high byte of each field: keys 4g+1 and 4g+3 (odd keys, in order)
        mag_o = lax.shift_right_logical(w, np.int32(4)) & _MAG_MASK
        sgn_o = w & _SIGN_MASK
        k_ref[half + c * 64:half + (c + 1) * 64, :] = _fix_and_sign(mag_o, sgn_o)

    # ---- score every query token of this sequence.
    cu_lo = cu_ref[s]
    cu_hi = cu_ref[s + 1]
    seq_len = sl_ref[s]
    q_len = cu_hi - cu_lo
    t_lo = jnp.minimum(jnp.maximum(cu_lo, 0), num_tokens)
    t_hi = jnp.minimum(jnp.maximum(cu_hi, 0), num_tokens)

    def token_body(t, carry):
        dots = lax.dot_general(
            q_ref[t], k_ref[...], (((1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        )                                               # (H, max_kv) f32
        wt = w_ref[t]                                   # (H, 128) f32
        limit = jnp.minimum(seq_len, seq_len - q_len + (t - cu_lo) + 1)
        g = lax.shift_right_logical(t, np.int32(3))
        r = t & np.int32(7)
        mine = lax.broadcasted_iota(jnp.int32, (8, 128), 0) == r
        for c in range(num_chunks):
            lanes = slice(c * 128, (c + 1) * 128)
            d = dots[:, lanes]                          # (H, 128)
            row = jnp.sum(jnp.maximum(d, 0.0) * wt, axis=0, keepdims=True)
            row = row * scale_ref[0, :, lanes]
            row = jnp.where(pos_ref[:, lanes] < limit, row, _NEG_INF)
            old = scores_ref[g, :, lanes]               # (8, 128)
            scores_ref[g, :, lanes] = jnp.where(
                mine, jnp.broadcast_to(row, (8, 128)), old)
        return carry

    lax.fori_loop(t_lo, t_hi, token_body, 0)

    # ---- after the last sequence: top-16 of every token row.
    @pl.when(s == num_seqs - 1)
    def _():
        def group_body(g, carry):
            cur = scores_ref[g]                         # (8, max_kv)
            iota = lax.broadcasted_iota(jnp.int32, cur.shape, 1)
            idxs = []
            for _ in range(TOP_K):
                idx = lax.argmax(cur, axis=1, index_dtype=jnp.int32)
                idxs.append(idx)
                cur = jnp.where(iota == jnp.expand_dims(idx, 1), _NEG_INF, cur)
            out_ref[g] = jnp.stack(idxs, axis=1)
            return carry

        lax.fori_loop(0, num_groups, group_body, 0)


def _run_pallas(q, indexer_weights, cache_kv, seq_lens, page_indices,
                cu_q_lens):
    num_tokens, num_heads, head_dim = q.shape
    num_pages, page_groups, packing, width = cache_kv.shape
    page_size = page_groups * packing
    num_seqs = seq_lens.shape[0]
    pages_per_seq = page_indices.shape[0] // num_seqs
    num_pi = num_seqs * pages_per_seq
    max_kv = pages_per_seq * page_size
    half = max_kv // 2
    num_groups = (num_tokens + 7) // 8
    page_idx = page_indices[:num_pi].astype(jnp.int32)

    # Key bytes in logical order: one gather of (page_groups, 4, 128) slices.
    keys_u8 = lax.gather(
        cache_kv, page_idx[:, None],
        lax.GatherDimensionNumbers(
            offset_dims=(1, 2, 3), collapsed_slice_dims=(0,),
            start_index_map=(0,)),
        slice_sizes=(1, page_groups, packing, head_dim),
        mode=lax.GatherScatterMode.CLIP,
    ).reshape(num_seqs, max_kv, head_dim)

    # Per-key E8M0 scales, logical order, then [even keys | odd keys].
    scale_u8 = cache_kv[:, :, :, head_dim].reshape(num_pages, page_size)
    scale_u8 = jnp.take(scale_u8, page_idx, axis=0, mode="clip")
    scales = lax.bitcast_convert_type(
        scale_u8, jnp.float8_e8m0fnu).astype(jnp.float32)
    scales = scales.reshape(num_seqs, half, 2)
    scales = jnp.concatenate([scales[:, :, 0], scales[:, :, 1]], axis=1)
    scales = scales.reshape(num_seqs, 1, max_kv)

    perm_pos = np.concatenate([np.arange(0, max_kv, 2), np.arange(1, max_kv, 2)])
    pos = jnp.asarray(perm_pos.reshape(1, max_kv).astype(np.int32))
    w3 = jnp.broadcast_to(
        indexer_weights.astype(jnp.float32)[:, :, None],
        (num_tokens, num_heads, 128))
    cu = cu_q_lens.astype(jnp.int32)
    sl = seq_lens.astype(jnp.int32)

    kernel = functools.partial(
        _kernel, num_seqs=num_seqs, num_tokens=num_tokens,
        num_groups=num_groups, max_kv=max_kv)
    extra = {}
    if jax.default_backend() != "tpu":
        extra["interpret"] = pltpu.InterpretParams()
    out = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(num_seqs,),
            in_specs=[
                pl.BlockSpec((1, max_kv, head_dim), lambda s, *_: (s, 0, 0)),
                pl.BlockSpec((1, 1, max_kv), lambda s, *_: (s, 0, 0)),
                pl.BlockSpec((1, max_kv), lambda s, *_: (0, 0)),
                pl.BlockSpec((num_tokens, num_heads, head_dim),
                             lambda s, *_: (0, 0, 0)),
                pl.BlockSpec((num_tokens, num_heads, 128),
                             lambda s, *_: (0, 0, 0)),
            ],
            out_specs=pl.BlockSpec((num_groups, 8, TOP_K),
                                   lambda s, *_: (0, 0, 0)),
            scratch_shapes=[
                pltpu.VMEM((max_kv, head_dim), jnp.bfloat16),
                pltpu.VMEM((num_groups, 8, max_kv), jnp.float32),
            ],
        ),
        out_shape=jax.ShapeDtypeStruct((num_groups, 8, TOP_K), jnp.int32),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",)),
        **extra,
    )(cu, sl, keys_u8, scales, pos, q, w3)

    # ---- tiny XLA epilogue: undo the even/odd layout, pad with -1, sort.
    idx = out.reshape(num_groups * 8, TOP_K)[:num_tokens]
    idx = jnp.where(idx < half, 2 * idx, 2 * (idx - half) + 1)

    tok = jnp.arange(num_tokens, dtype=jnp.int32)
    seq = jnp.sum((cu[None, :] <= tok[:, None]).astype(jnp.int32), axis=1) - 1
    seq_ok = (seq >= 0) & (seq < num_seqs)
    seq_c = jnp.clip(seq, 0, num_seqs - 1)
    cu_s = cu[seq_c]
    q_len = cu[seq_c + 1] - cu_s
    sl_s = sl[seq_c]
    limit = jnp.minimum(sl_s, sl_s - q_len + (tok - cu_s) + 1)
    n_valid = jnp.where(seq_ok, jnp.clip(limit, 0, max_kv), 0)
    order = jnp.arange(TOP_K, dtype=jnp.int32)
    idx = jnp.where(order[None, :] < n_valid[:, None], idx, -1)

    # Rank sort of 16 values per row (ties, i.e. the -1 pads, by position).
    a = idx[:, :, None]
    b = idx[:, None, :]
    before = (b < a) | ((b == a) & (order[None, None, :] < order[None, :, None]))
    rank = jnp.sum(before.astype(jnp.int32), axis=2)            # (T, 16)
    onehot = rank[:, :, None] == order[None, None, :]           # (T, i, r)
    return jnp.sum(jnp.where(onehot, a, 0), axis=1).astype(jnp.int32)


def run(q, indexer_weights, cache_kv, seq_lens, page_indices, cu_q_lens,
        distribution):
    num_tokens, num_heads, head_dim = q.shape
    num_pages, page_groups, packing, width = cache_kv.shape
    num_seqs = seq_lens.shape[0]
    page_size = page_groups * packing
    pages_per_seq = page_indices.shape[0] // max(num_seqs, 1)
    max_kv = pages_per_seq * page_size
    fast = (
        head_dim == 128
        and packing == 4
        and page_size == 128
        and width > head_dim
        and q.dtype == jnp.bfloat16
        and cache_kv.dtype == jnp.uint8
        and num_heads % 16 == 0
        and num_seqs >= 1
        and num_tokens >= 1
        and pages_per_seq >= 1
        and max_kv % 128 == 0
        and max_kv >= TOP_K
        and max_kv <= 8192
        and cu_q_lens.shape[0] == num_seqs + 1
        and num_tokens * num_heads * 640 + max_kv * (num_tokens * 4 + 4096)
        <= 20 * 1024 * 1024
    )
    if fast:
        return _run_pallas(q, indexer_weights, cache_kv, seq_lens,
                           page_indices, cu_q_lens)
    return _run_xla(q, indexer_weights, cache_kv, seq_lens, page_indices,
                    cu_q_lens, distribution)

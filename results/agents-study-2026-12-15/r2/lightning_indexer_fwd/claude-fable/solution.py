"""Lightning Indexer forward: one fused Pallas TPU kernel (DMA pages -> FP8 MXU scores -> top-k)."""

import functools

import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

TOP_K = 16
_SENT = -(2 ** 31)  # below the order key of every non-NaN float32
_BIG = 2 ** 31 - 1
_NUM_ACC = 4
_KV_VMEM_BUDGET = 28 * 1024 * 1024
_VMEM_LIMIT = 56 * 1024 * 1024


def _xla_run(q, indexer_weights, cache_kv, seq_lens, page_indices, cu_q_lens):
    """Plain-XLA path for shapes the kernel does not cover."""
    head_dim = q.shape[-1]
    num_pages, page_groups, packing, width = cache_kv.shape
    page_size = page_groups * packing
    flat = cache_kv.reshape(num_pages, page_size, width)
    aligned_dim = ((head_dim + 127) // 128) * 128
    keys = lax.bitcast_convert_type(flat[:, :, :head_dim], jnp.float8_e4m3fn)
    scales = lax.bitcast_convert_type(
        flat[:, :, aligned_dim], jnp.float8_e8m0fnu).astype(jnp.float32)
    num_seqs = seq_lens.shape[0]
    pages_per_seq = page_indices.shape[0] // num_seqs
    page_table = page_indices.reshape(num_seqs, pages_per_seq)
    max_kv_len = pages_per_seq * page_size
    token_ids = jnp.arange(q.shape[0], dtype=jnp.int32)
    seq_raw = jnp.sum(token_ids[:, None] >= cu_q_lens[None, :], axis=1) - 1
    ok = (seq_raw >= 0) & (seq_raw < num_seqs)
    seq_ids = jnp.clip(seq_raw, 0, num_seqs - 1)

    def score_token(token):
        seq = seq_ids[token]
        seq_keys = keys[page_table[seq]].reshape(max_kv_len, head_dim)
        seq_scales = scales[page_table[seq]].reshape(max_kv_len)
        dots = jnp.einsum("hd,kd->hk", q[token], seq_keys.astype(jnp.float32),
                          preferred_element_type=jnp.float32)
        scores = (jnp.maximum(dots, 0.0)
                  * indexer_weights[token, :, None]).sum(axis=0) * seq_scales
        q_len = cu_q_lens[seq + 1] - cu_q_lens[seq]
        query_position = seq_lens[seq] - q_len + token - cu_q_lens[seq]
        positions = jnp.arange(max_kv_len, dtype=jnp.int32)
        visible = ((positions < seq_lens[seq]) & (positions <= query_position)
                   & ok[token])
        return jnp.where(visible, scores, -jnp.inf)

    scores = jax.vmap(score_token)(token_ids)
    top_scores, top_indices = lax.top_k(scores, TOP_K)
    top_indices = jnp.where(jnp.isfinite(top_scores), top_indices, -1)
    return jnp.sort(top_indices.astype(jnp.int32), axis=-1)


def _row_reduce(x, op):
    return jnp.broadcast_to(op(x, axis=1, keepdims=True), x.shape)


def _kernel(pidx_ref, tseq_ref, q_ref, w_ref, eff_ref, kv_hbm, out_ref,
            kv_ref, sc_ref, tiles_ref, sem, *, num_tokens, num_seqs,
            pages_per_seq, page_groups, num_pages, num_heads, head_dim,
            kv_len, num_groups):
    width = kv_hbm.shape[-1]
    num_tiles = kv_len // 128

    # ---- Phase 0: one DMA per page, every sequence's pages land in VMEM. ----
    for s in range(num_seqs):
        for j in range(pages_per_seq):
            page = pidx_ref[s * pages_per_seq + j]
            page = jnp.minimum(jnp.maximum(page, 0), num_pages - 1)
            pltpu.make_async_copy(
                kv_hbm.at[page],
                kv_ref.at[s, pl.ds(j * page_groups, page_groups)],
                sem,
            ).start()
    pltpu.make_async_copy(kv_ref, kv_ref, sem).wait()

    # ---- Phase 1: per-token scores (bf16 x fp8 on the MXU, f32 accumulate). ----
    def tok_body(t, carry):
        s = tseq_ref[t]
        kv = kv_ref[s]
        flat = kv.reshape(-1, width)
        keys = pltpu.bitcast(flat[:, :head_dim], jnp.float8_e4m3fn)
        keys = keys.reshape(kv_len, head_dim)
        scale = pltpu.bitcast(
            flat[:, head_dim:head_dim + 1].T, jnp.float8_e8m0fnu
        ).astype(jnp.bfloat16)
        rows = q_ref[t]
        w = w_ref[t]
        st = jnp.einsum("nd,md->nm", rows, keys,
                        preferred_element_type=jnp.float32)
        st = st.reshape(1, num_heads, kv_len)
        st = jnp.maximum(st, 0.0) * w[:, :, None]
        ssum = st.sum(axis=1) * scale
        sc_ref[t] = ssum.reshape(-1, num_tiles, 128)[0]
        return carry

    lax.fori_loop(0, num_tokens, tok_body, 0)

    # ---- Phase 2: exact top-k, 8 tokens per (8, 128) tile, sorted indices. ----
    lanes = lax.broadcasted_iota(jnp.int32, (8, 128), 1)

    def group_body(g, carry):
        x = sc_ref[pl.ds(g * 8, 8)]
        eff = eff_ref[g]
        for m in range(num_tiles):
            sc = x[:, m, :] + 0.0
            pos = lanes + (m * 128)
            bits = lax.bitcast_convert_type(sc, jnp.int32)
            sign = lax.shift_right_arithmetic(bits, jnp.int32(31))
            o = lax.bitwise_xor(bits, lax.bitwise_and(sign, jnp.int32(_BIG)))
            tiles_ref[m] = jnp.where(pos < eff, o, jnp.int32(_SENT))

        sent = jnp.full((8, 128), _SENT, jnp.int32)
        big = jnp.full((8, 128), _BIG, jnp.int32)
        out = big
        i_prev = None
        nacc = min(_NUM_ACC, num_tiles)
        for r in range(TOP_K):
            cv = [sent] * nacc
            cp = [big] * nacc
            for m in range(num_tiles):
                pos = lanes + (m * 128)
                t = tiles_ref[m]
                if i_prev is not None:
                    t = jnp.where(pos == i_prev, jnp.int32(_SENT), t)
                    tiles_ref[m] = t
                a = m % nacc
                gt = t > cv[a]
                cv[a] = jnp.maximum(cv[a], t)
                cp[a] = jnp.where(gt, pos, cp[a])
            best = cv[0]
            for a in range(1, nacc):
                best = jnp.maximum(best, cv[a])
            mx = _row_reduce(best, jnp.max)
            cand = jnp.where(cv[0] == mx, cp[0], big)
            for a in range(1, nacc):
                cand = jnp.minimum(cand, jnp.where(cv[a] == mx, cp[a], big))
            ip = _row_reduce(cand, jnp.min)
            i_prev = ip
            val = jnp.where(mx > sent, ip, jnp.int32(-(r + 1)))
            out = jnp.where(lanes == r, val, out)

        # Ascending order; exhausted slots hold distinct negatives -> -1.
        res = jnp.zeros((8, 128), jnp.int32)
        for r in range(TOP_K):
            mn = _row_reduce(out, jnp.min)
            res = jnp.where(lanes == r, mn, res)
            out = jnp.where(out == mn, big, out)
        out_ref[g] = jnp.maximum(res, jnp.int32(-1))
        return carry

    lax.fori_loop(0, num_groups, group_body, 0)


def run(q, indexer_weights, cache_kv, seq_lens, page_indices, cu_q_lens,
        distribution):
    del distribution
    num_tokens, num_heads, head_dim = q.shape
    num_pages, page_groups, packing, width = cache_kv.shape
    num_seqs = seq_lens.shape[0]
    pages_per_seq = page_indices.shape[0] // max(num_seqs, 1)
    page_size = page_groups * packing
    kv_len = pages_per_seq * page_size
    kv_bytes = num_seqs * kv_len * width

    supported = (
        packing == 4
        and head_dim % 128 == 0
        and width % 128 == 0
        and width >= head_dim + 128
        and num_heads % 2 == 0
    )
    supported = (
        supported
        and kv_len % 128 == 0
        and kv_len >= 128
        and page_groups % 8 == 0
        and num_seqs >= 1
        and pages_per_seq >= 1
        and num_tokens >= 1
        and kv_bytes <= _KV_VMEM_BUDGET
        and q.dtype == jnp.bfloat16
    )
    if not supported:
        return _xla_run(q, indexer_weights, cache_kv, seq_lens, page_indices,
                        cu_q_lens)

    num_groups = (num_tokens + 7) // 8
    t8 = num_groups * 8
    num_tiles = kv_len // 128

    # Token metadata (tiny XLA ops): owning sequence and visible length.
    tok = jnp.arange(t8, dtype=jnp.int32)
    cu = cu_q_lens.astype(jnp.int32)
    seq_raw = jnp.sum((tok[:, None] >= cu[None, :]).astype(jnp.int32),
                      axis=1) - 1
    ok = (seq_raw >= 0) & (seq_raw < num_seqs) & (tok < num_tokens)
    seq = jnp.clip(seq_raw, 0, num_seqs - 1)
    sl = seq_lens.astype(jnp.int32)[seq]
    q_len = cu[seq + 1] - cu[seq]
    qpos = sl - q_len + tok - cu[seq]
    eff = jnp.where(ok, jnp.minimum(sl, qpos + 1), 0)
    eff_b = jnp.broadcast_to(eff[:, None], (t8, 128)).reshape(
        num_groups, 8, 128)

    w3 = indexer_weights.astype(jnp.float32).reshape(num_tokens, 1, num_heads)

    kernel = functools.partial(
        _kernel, num_tokens=num_tokens, num_seqs=num_seqs,
        pages_per_seq=pages_per_seq, page_groups=page_groups,
        num_pages=num_pages, num_heads=num_heads, head_dim=head_dim,
        kv_len=kv_len, num_groups=num_groups)

    extra = {}
    if jax.default_backend() != "tpu":
        extra["interpret"] = pltpu.InterpretParams()

    out = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(1,),
            in_specs=[
                pl.BlockSpec((num_tokens, num_heads, head_dim),
                             lambda i, *_: (0, 0, 0)),
                pl.BlockSpec((num_tokens, 1, num_heads),
                             lambda i, *_: (0, 0, 0)),
                pl.BlockSpec((num_groups, 8, 128), lambda i, *_: (0, 0, 0)),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ],
            out_specs=pl.BlockSpec((num_groups, 8, 128),
                                   lambda i, *_: (0, 0, 0)),
            scratch_shapes=[
                pltpu.VMEM((num_seqs, pages_per_seq * page_groups, 4, width),
                           jnp.uint8),
                pltpu.VMEM((t8, num_tiles, 128), jnp.float32),
                pltpu.VMEM((num_tiles, 8, 128), jnp.int32),
                pltpu.SemaphoreType.DMA(()),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=_VMEM_LIMIT,
        ),
        out_shape=jax.ShapeDtypeStruct((num_groups, 8, 128), jnp.int32),
        name="lightning_indexer_fused",
        **extra,
    )(page_indices.astype(jnp.int32), seq.astype(jnp.int32), q, w3, eff_b,
      cache_kv)
    return out.reshape(t8, 128)[:num_tokens, :TOP_K]

"""SparseMLA forward as one Pallas TPU kernel (dense-per-sequence formulation).

Instead of gathering 512 rows per token, each sequence's (logical-page-ordered)
packed cache is dequantized once into VMEM, and every query token of that
sequence attends densely to it with a per-token multiplicity mask built from
the top-k list (log(count) added to logits; -inf where unselected).  Only the
128-position chunks up to the sequence's largest selected index are processed.
The whole packed cache is DMA'd to VMEM once (overlapped with mask building).

RoPE (64 BF16 dims, four tokens per packed row) is expanded on the MXU into a
block-diagonal 256-lane layout; q's RoPE part is lane-tiled to match and the
output is folded back.  Logical layout of the 768-lane KV row:
  [nope 0:128 | 128:256 | 256:384 | 384:448 + zeros | ropeLo x4 | ropeHi x4]
"""

import functools

import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

NOPE_DIM = 448
NOPE_SCALE_PERIOD = 64
NEG = -1e30
KW = 768  # expanded KV / q width


# ----------------------------------------------------------------------------
# Plain-XLA fallback (only for shapes the kernel does not support).
# ----------------------------------------------------------------------------
def _dequantize_cache(cache_kv_nope, cache_kv_rope):
    num_pages, page_size, _ = cache_kv_nope.shape
    words = lax.bitcast_convert_type(cache_kv_nope, jnp.uint32)
    slabs = jnp.stack(
        [((words >> (8 * b)) & 0xFF).astype(jnp.uint8) for b in range(4)],
        axis=-2,
    ).reshape(num_pages, page_size, 512)
    quant = lax.bitcast_convert_type(
        slabs[..., :NOPE_DIM], jnp.float8_e4m3fn
    ).reshape(
        num_pages, page_size, NOPE_DIM // NOPE_SCALE_PERIOD, NOPE_SCALE_PERIOD
    )
    scales = lax.bitcast_convert_type(
        slabs[..., NOPE_DIM:], jnp.float8_e8m0fnu
    )
    nope = (
        quant.astype(jnp.bfloat16) * scales[..., None, :].astype(jnp.bfloat16)
    ).reshape(num_pages, page_size, NOPE_DIM)
    rope_words = lax.bitcast_convert_type(
        cache_kv_rope.reshape(num_pages, page_size, 32), jnp.uint32
    )
    rope_bits = jnp.concatenate(
        [rope_words & 0xFFFF, rope_words >> 16], axis=-1
    ).astype(jnp.uint16)
    rope = lax.bitcast_convert_type(rope_bits, jnp.bfloat16)
    return jnp.concatenate([nope, rope], axis=-1)


def _xla_run(q, cache_kv_nope, cache_kv_rope, topk_indices, page_indices,
             cu_q_lens, distribution, attention_sinks, swa_accumulation, swa_l,
             swa_m):
    kv = _dequantize_cache(cache_kv_nope, cache_kv_rope)
    max_num_tokens = q.shape[0]
    _, page_size, _ = cache_kv_nope.shape
    max_num_seqs = cu_q_lens.shape[0] - 1
    pages_per_seq = page_indices.shape[0] // max_num_seqs
    page_table = page_indices.reshape(max_num_seqs, pages_per_seq)
    valid_seq = jnp.arange(max_num_seqs, dtype=jnp.int32) < distribution[2]
    tokens_per_seq = jnp.where(valid_seq, cu_q_lens[1:] - cu_q_lens[:-1], 0)
    seq_ids = jnp.repeat(
        jnp.arange(max_num_seqs, dtype=jnp.int32), tokens_per_seq,
        total_repeat_length=max_num_tokens,
    )
    valid = topk_indices != -1
    safe = jnp.where(valid, topk_indices, 0)
    physical_pages = jnp.take_along_axis(
        page_table[seq_ids], jnp.clip(safe // page_size, 0, pages_per_seq - 1),
        axis=-1,
    )
    gathered = kv[physical_pages, safe % page_size]
    gathered = jnp.where(valid[..., None], gathered, 0)
    logits = jnp.einsum(
        "lhd,lkd->lhk", q, gathered, preferred_element_type=jnp.float32
    )
    logits = jnp.where(
        valid[:, None, :], logits, jnp.finfo(jnp.float32).min
    )
    m = jnp.maximum(swa_m, logits.max(axis=-1))
    previous_scale = jnp.exp(swa_m - m)
    probabilities = jnp.exp(logits - m[..., None])
    denominator = (
        swa_l * previous_scale + probabilities.sum(axis=-1)
        + jnp.exp(attention_sinks[None, :] - m)
    )
    numerator = (
        swa_accumulation.astype(jnp.float32) * previous_scale[..., None]
        + jnp.einsum(
            "lhk,lkd->lhd", probabilities, gathered,
            preferred_element_type=jnp.float32,
        )
    )
    return (numerator / denominator[..., None]).astype(q.dtype)


# ----------------------------------------------------------------------------
# Pallas kernel.
# ----------------------------------------------------------------------------
def _bits_f32(x):
    return pltpu.bitcast(x, jnp.float32)


def _kernel(pt_ref, cu_ref, dist_ref, tmax_ref,
            topk_ref, q_ref, swa_ref, aux_ref,
            nope_hbm, rope_hbm,
            out_ref,
            nope_v, rope_v, sem, kv_scr, lg_scr, acc_scr, cnt_scr, rope_scr,
            *, T, H, PS, PPS, S, NC, NCP, K, TBS, TBB):
    CP = 128 // PS          # pages per 128-position chunk
    RR = PS // 4            # rope rows per page
    f32, bf16, i32 = jnp.float32, jnp.bfloat16, jnp.int32
    SIGN = jnp.int32(-(2 ** 31))

    cp_n = pltpu.make_async_copy(nope_hbm, nope_v, sem.at[0])
    cp_r = pltpu.make_async_copy(rope_hbm, rope_v, sem.at[1])
    cp_n.start()
    cp_r.start()

    rope_scr[...] = jnp.zeros(rope_scr.shape, i32)

    # ---- per-token log-multiplicity masks: cnt[c, lo] = #{k: topk[k] == 128c+lo}
    iota_hi = lax.broadcasted_iota(i32, (NCP, K), 0)
    iota_lo = lax.broadcasted_iota(i32, (128, K), 0)
    for t in range(T):
        row = topk_ref[t:t + 1, :]
        hi = row >> 7
        lo = row & 127
        at = jnp.where(iota_hi == hi, 1.0, 0.0).astype(bf16)
        bt = jnp.where(iota_lo == lo, 1.0, 0.0).astype(bf16)
        cnt = lax.dot_general(at, bt, (((1,), (1,)), ((), ())),
                              preferred_element_type=f32)
        lc = jnp.where(cnt > 0.5, jnp.log(jnp.maximum(cnt, 1.0)), NEG)
        for c in range(NC):
            cnt_scr[t, c] = lc[c:c + 1, :]

    cp_n.wait()
    cp_r.wait()

    def dequant_chunk(s, c):
        lane = lax.broadcasted_iota(i32, (128, 128), 1)
        row_p = lax.broadcasted_iota(i32, (128, 128), 0)
        sel = jnp.where((row_p >> 2) == lane, 1.0, 0.0).astype(bf16)
        lane2 = lax.broadcasted_iota(i32, (128, 256), 1)
        rowp2 = lax.broadcasted_iota(i32, (128, 256), 0)
        rope_keep = ((lane2 & 127) >> 5) == (rowp2 & 3)
        base = s * PPS
        pages = [pt_ref[base + jnp.minimum(c * CP + jj, PPS - 1)]
                 for jj in range(CP)]
        w = jnp.concatenate([nope_v[p] for p in pages], axis=0)  # [128,128]
        for jj in range(CP):
            rope_scr[jj * RR:(jj + 1) * RR, :] = rope_v[pages[jj]]
        sc_word = jnp.where(lane < 64, pltpu.roll(w, 64, 1), w)
        scale = _bits_f32(((sc_word >> 1) & 0x7F800000) + (120 << 23))
        planes = []
        for b in range(4):
            if b < 3:
                mag = (w << (20 - 8 * b)) & 0x07F00000
                sgn = (w << (24 - 8 * b)) & SIGN
            else:
                mag = (w >> 4) & 0x07F00000
                sgn = w & SIGN
            f = _bits_f32(mag | sgn) * scale
            if b == 3:
                f = jnp.where(lane < 64, f, 0.0)
            planes.append(f.astype(bf16))
        r = rope_scr[...]
        rl = _bits_f32(r << 16).astype(bf16)
        rh = _bits_f32(r & jnp.int32(-65536)).astype(bf16)
        r2 = jnp.concatenate([rl, rh], axis=1)                    # [128,256]
        e = jnp.dot(sel, r2, preferred_element_type=f32)          # [128,256]
        e = jnp.where(rope_keep, e, 0.0).astype(bf16)
        kv = jnp.concatenate(planes + [e], axis=1)                # [128,768]
        kv_scr[pl.ds(pl.multiple_of(c * 128, 128), 128), :] = kv

    def block(TB, ts, lo_tok, hi_tok, nch):
        M = TB * H
        r0 = pl.multiple_of(ts * H, H)
        lane_m = lax.broadcasted_iota(i32, (M, 128), 1)
        q = q_ref[pl.ds(r0, M), :]
        x = q[:, 384:512].astype(f32)
        z = jnp.where(lane_m < 64, pltpu.roll(x, 64, 1), x)
        zr = pltpu.roll(z, 32, 1)
        first = (lane_m & 63) < 32
        ql4 = jnp.where(first, z, zr)
        qh4 = jnp.where(first, zr, z)
        q768 = jnp.concatenate(
            [q[:, :384], jnp.where(lane_m < 64, x, 0.0).astype(bf16),
             ql4.astype(bf16), qh4.astype(bf16)], axis=1)

        def lc_rows(c):
            parts = [jnp.broadcast_to(cnt_scr[ts + tt, c], (H, 128))
                     for tt in range(TB)]
            return parts[0] if TB == 1 else jnp.concatenate(parts, axis=0)

        def p1(c, mrun):
            kvc = kv_scr[pl.ds(pl.multiple_of(c * 128, 128), 128), :]
            lg = lax.dot_general(q768, kvc, (((1,), (1,)), ((), ())),
                                 preferred_element_type=f32) + lc_rows(c)
            lg_scr[c, pl.ds(0, M), :] = lg
            return jnp.maximum(mrun, jnp.max(lg, axis=1, keepdims=True))

        mrun = lax.fori_loop(0, nch, p1, jnp.full((M, 1), NEG, f32))
        aux = aux_ref[pl.ds(r0, M), :]
        swa_m = aux[:, 0:1]
        swa_l = aux[:, 1:2]
        sink = aux[:, 2:3]
        m = jnp.maximum(swa_m, mrun)
        acc_scr[pl.ds(0, M), :] = jnp.zeros((M, KW), f32)

        def p2(c, l):
            kvc = kv_scr[pl.ds(pl.multiple_of(c * 128, 128), 128), :]
            p = jnp.exp(lg_scr[c, pl.ds(0, M), :] - m)
            acc_scr[pl.ds(0, M), :] += jnp.dot(
                p.astype(bf16), kvc, preferred_element_type=f32)
            return l + jnp.sum(p, axis=1, keepdims=True)

        l = lax.fori_loop(0, nch, p2, jnp.zeros((M, 1), f32))
        e = jnp.exp(swa_m - m)
        den = swa_l * e + l + jnp.exp(sink - m)
        inv = 1.0 / den
        acc = acc_scr[pl.ds(0, M), :]
        a4 = acc[:, 512:640]
        a5 = acc[:, 640:768]
        fl = a4 + pltpu.roll(a4, 64, 1)
        fl = fl + pltpu.roll(fl, 32, 1)
        fh = a5 + pltpu.roll(a5, 64, 1)
        fh = fh + pltpu.roll(fh, 32, 1)
        b3 = jnp.where(lane_m < 64, acc[:, 384:512],
                       jnp.where(lane_m < 96, fl, fh))
        num = jnp.concatenate([acc[:, :384], b3], axis=1)
        swa = swa_ref[pl.ds(r0, M), :].astype(f32)
        res = (swa * e + num) * inv
        rowi = lax.broadcasted_iota(i32, (M, 512), 0)
        valid = (rowi >= (lo_tok - ts) * H) & (rowi < (hi_tok - ts) * H)
        old = out_ref[pl.ds(r0, M), :].astype(f32)
        out_ref[pl.ds(r0, M), :] = jnp.where(valid, res, old).astype(
            out_ref.dtype)

    nseq = jnp.minimum(dist_ref[2], S)

    def seq_body(s, carry):
        t0 = cu_ref[s]
        t1 = cu_ref[s + 1]

        @pl.when(t1 > t0)
        def _():
            mx = lax.fori_loop(t0, t1, lambda t, a: jnp.maximum(a, tmax_ref[t]),
                               jnp.int32(-1))
            nch = jnp.minimum((mx + 128) // 128, NC)

            def dq(c, cc):
                dequant_chunk(s, c)
                return cc
            lax.fori_loop(0, nch, dq, 0)
            L = t1 - t0

            @pl.when(L <= TBS)
            def _():
                block(TBS, jnp.minimum(t0, T - TBS), t0, t1, nch)

            @pl.when(L > TBS)
            def _():
                nb = (L + TBB - 1) // TBB

                def bb(j, cc):
                    lo_tok = t0 + j * TBB
                    block(TBB, jnp.minimum(lo_tok, T - TBB), lo_tok, t1, nch)
                    return cc
                lax.fori_loop(0, nb, bb, 0)
        return carry

    lax.fori_loop(0, nseq, seq_body, 0)


def _supported(q, cache_kv_nope, cache_kv_rope, topk_indices, page_indices,
               cu_q_lens):
    T, H, D = q.shape
    P, PS, W = cache_kv_nope.shape
    S = cu_q_lens.shape[0] - 1
    return (D == 512 and W == 128 and H % 16 == 0 and PS % 4 == 0
            and 128 % PS == 0 and cache_kv_rope.shape == (P, PS // 4, 128)
            and topk_indices.shape[1] % 128 == 0 and S >= 1
            and page_indices.shape[0] % S == 0)


def run(q, cache_kv_nope, cache_kv_rope, topk_indices, page_indices,
        cu_q_lens, distribution, attention_sinks, swa_accumulation, swa_l,
        swa_m):
    if not _supported(q, cache_kv_nope, cache_kv_rope, topk_indices,
                      page_indices, cu_q_lens):
        return _xla_run(q, cache_kv_nope, cache_kv_rope, topk_indices,
                        page_indices, cu_q_lens, distribution, attention_sinks,
                        swa_accumulation, swa_l, swa_m)
    T, H, D = q.shape
    P, PS, _ = cache_kv_nope.shape
    S = cu_q_lens.shape[0] - 1
    PPS = page_indices.shape[0] // S
    K = topk_indices.shape[1]
    NC = -(-(PPS * PS) // 128)
    NCP = max(16, -(-NC // 16) * 16)
    TBB = max(1, min(T, 256 // H))
    TBS = 1
    MMAX = TBB * H

    q2 = q.reshape(T * H, D)
    swa2 = swa_accumulation.reshape(T * H, D)
    aux = jnp.stack(
        [swa_m, swa_l,
         jnp.broadcast_to(attention_sinks[None, :].astype(jnp.float32), (T, H))],
        axis=-1).reshape(T * H, 3)
    tmax = jnp.max(topk_indices, axis=1)

    kern = functools.partial(_kernel, T=T, H=H, PS=PS, PPS=PPS, S=S, NC=NC,
                             NCP=NCP, K=K, TBS=TBS, TBB=TBB)
    smem = pl.BlockSpec(memory_space=pltpu.SMEM)
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    anyspec = pl.BlockSpec(memory_space=pl.ANY)
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    out = pl.pallas_call(
        kern,
        out_shape=jax.ShapeDtypeStruct((T * H, D), q.dtype),
        in_specs=[smem, smem, smem, smem, vmem, vmem, vmem, vmem,
                  anyspec, anyspec],
        out_specs=vmem,
        scratch_shapes=[
            pltpu.VMEM(cache_kv_nope.shape, jnp.int32),
            pltpu.VMEM(cache_kv_rope.shape, jnp.int32),
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.VMEM((NC * 128, KW), jnp.bfloat16),
            pltpu.VMEM((NC, MMAX, 128), jnp.float32),
            pltpu.VMEM((MMAX, KW), jnp.float32),
            pltpu.VMEM((T, NC, 1, 128), jnp.float32),
            pltpu.VMEM((128, 128), jnp.int32),
        ],
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=60 * 1024 * 1024),
        **kwargs,
    )(page_indices, cu_q_lens, distribution, tmax, topk_indices, q2, swa2, aux,
      cache_kv_nope, cache_kv_rope)
    return out.reshape(T, H, D)

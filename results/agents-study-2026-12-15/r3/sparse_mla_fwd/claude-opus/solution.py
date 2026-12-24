"""SparseMLA forward: per-sequence dense dequant in VMEM + count-weighted masked attention (Pallas TPU).

For each sequence, the pages that can hold selected positions are DMA'd from the packed cache into VMEM
(double-buffered across sequences) and dequantized once into a BF16 KV tile.  Each query block then runs a
dense masked attention over that tile, where the mask is log(count of each position in the token's top-k)
built with a one-hot matmul on the MXU (so duplicates count exactly like the reference sum).
"""

import functools

import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

NOPE_DIM = 448
NOPE_SCALE_PERIOD = 64
D = 512
CP = 16  # pages per KV chunk


# ----------------------------------------------------------------------------------------------
# Plain-XLA fallback (same as baseline) for shapes the kernel does not cover (untimed tiny cases).
# ----------------------------------------------------------------------------------------------
def _dequantize_cache(cache_kv_nope, cache_kv_rope):
    num_pages, page_size, _ = cache_kv_nope.shape
    words = lax.bitcast_convert_type(cache_kv_nope, jnp.uint32)
    slabs = jnp.stack(
        [((words >> (8 * b)) & 0xFF).astype(jnp.uint8) for b in range(4)],
        axis=-2,
    ).reshape(num_pages, page_size, 512)
    quant = lax.bitcast_convert_type(
        slabs[..., :NOPE_DIM], jnp.float8_e4m3fn
    ).reshape(num_pages, page_size, NOPE_DIM // NOPE_SCALE_PERIOD, NOPE_SCALE_PERIOD)
    scales = lax.bitcast_convert_type(slabs[..., NOPE_DIM:], jnp.float8_e8m0fnu)
    nope = (quant.astype(jnp.bfloat16) * scales[..., None, :].astype(jnp.bfloat16)).reshape(
        num_pages, page_size, NOPE_DIM)
    rope_words = lax.bitcast_convert_type(
        cache_kv_rope.reshape(num_pages, page_size, 32), jnp.uint32)
    rope_bits = jnp.concatenate([rope_words & 0xFFFF, rope_words >> 16], axis=-1).astype(jnp.uint16)
    rope = lax.bitcast_convert_type(rope_bits, jnp.bfloat16)
    return jnp.concatenate([nope, rope], axis=-1)


def _xla_run(q, cache_kv_nope, cache_kv_rope, topk_indices, page_indices, cu_q_lens, distribution,
             attention_sinks, swa_accumulation, swa_l, swa_m):
    kv = _dequantize_cache(cache_kv_nope, cache_kv_rope)
    max_num_tokens = q.shape[0]
    _, page_size, _ = cache_kv_nope.shape
    max_num_seqs = cu_q_lens.shape[0] - 1
    pages_per_seq = page_indices.shape[0] // max_num_seqs
    page_table = page_indices.reshape(max_num_seqs, pages_per_seq)
    valid_seq = jnp.arange(max_num_seqs, dtype=jnp.int32) < distribution[2]
    tokens_per_seq = jnp.where(valid_seq, cu_q_lens[1:] - cu_q_lens[:-1], 0)
    seq_ids = jnp.repeat(jnp.arange(max_num_seqs, dtype=jnp.int32), tokens_per_seq,
                         total_repeat_length=max_num_tokens)
    valid = topk_indices != -1
    safe = jnp.where(valid, topk_indices, 0)
    physical_pages = jnp.take_along_axis(
        page_table[seq_ids], jnp.clip(safe // page_size, 0, pages_per_seq - 1), axis=-1)
    gathered = kv[physical_pages, safe % page_size]
    gathered = jnp.where(valid[..., None], gathered, 0)
    logits = jnp.einsum("lhd,lkd->lhk", q, gathered, preferred_element_type=jnp.float32)
    logits = jnp.where(valid[:, None, :], logits, jnp.finfo(jnp.float32).min)
    m = jnp.maximum(swa_m, logits.max(axis=-1))
    previous_scale = jnp.exp(swa_m - m)
    probabilities = jnp.exp(logits - m[..., None])
    denominator = (swa_l * previous_scale + probabilities.sum(axis=-1)
                   + jnp.exp(attention_sinks[None, :] - m))
    numerator = (swa_accumulation.astype(jnp.float32) * previous_scale[..., None]
                 + jnp.einsum("lhk,lkd->lhd", probabilities, gathered,
                              preferred_element_type=jnp.float32))
    return (numerator / denominator[..., None]).astype(q.dtype)


# ----------------------------------------------------------------------------------------------
# Pallas kernel
# ----------------------------------------------------------------------------------------------
def _bits_f32(x):
    return lax.bitcast_convert_type(x, jnp.float32)


def _bits_i32(x):
    return lax.bitcast_convert_type(x, jnp.int32)


def _roll(x, shift):
    shift %= 128
    if shift == 0:
        return x
    return pltpu.roll(x, shift, 1)


def _dequant(w, rw, g):
    """w: [n,128] int32 packed NoPE words, rw: [n,128] int32 rope rows (token's words at lanes 32g..).

    Returns [n, 512] bf16: element d = b*128 + l is byte b of lane l (NoPE, d < 448) and lanes 64..127
    of the last slab hold the 64 RoPE values."""
    lane = lax.broadcasted_iota(jnp.int32, w.shape, 1)
    e_raw = lax.shift_right_logical(w, 24)
    e = jnp.where(lane < 64, _roll(e_raw, 64), e_raw)            # E8M0 scale for lane l%64
    big_e = lax.shift_left(e - 7, 23)                             # exponent rebias + scale
    sub_s = _bits_f32(lax.shift_left(e - 9, 23))                  # 2^(e-136) for subnormals
    sign_mask = jnp.int32(-2147483648)
    slabs = []
    for b in range(4):
        tb = lax.shift_left(w, 24 - 8 * b) if b < 3 else w
        x7 = lax.shift_right_logical(tb, 4) & 0x07F00000           # exp4|mant3 at bits 20..26
        sign = tb & sign_mask
        fn = (x7 + big_e) | sign
        fs = _bits_i32(lax.shift_right_logical(x7, 20).astype(jnp.float32) * sub_s) | sign
        slabs.append(jnp.where(x7 < 0x00800000, fs, fn))
    lo = lax.shift_left(_roll(rw, 64 - 32 * g), 16)
    hi = _roll(rw, 96 - 32 * g) & jnp.int32(-65536)
    rope = jnp.where(lane < 96, lo, hi)
    slabs[3] = jnp.where(lane < 64, slabs[3], rope)
    return jnp.concatenate([_bits_f32(x).astype(jnp.bfloat16) for x in slabs], axis=1)


def _make_kernel(*, S, T, H, K, PS, PPS, NC, C, RS, NHp, TQB, THR):
    CH = C // 128
    NT_DIMS = (((1,), (1,)), ((), ()))

    def kernel(pages_ref, info_ref, topk_ref, stats_ref, q_hbm, swa_hbm, nope_hbm, rope_hbm,
               out_hbm, nope_buf, rope_buf, kv_scr, s_scr, acc_scr, q_v, swa_v, o_v, cnt_scr,
               m_scr, l_scr, sem_kv, sem_io):
        s = pl.program_id(0)
        slot = s % 2

        def fetch(seq, sl, start):
            n = info_ref[3 * S + seq]

            def body(p, carry):
                phys = pages_ref[seq * PPS + p]
                c1 = pltpu.make_async_copy(nope_hbm.at[phys], nope_buf.at[sl, pl.ds(p * PS, PS)],
                                           sem_kv.at[0, sl])
                c2 = pltpu.make_async_copy(rope_hbm.at[phys],
                                           rope_buf.at[sl, pl.ds(p * RS, PS // 4)],
                                           sem_kv.at[1, sl])
                if start:
                    c1.start()
                    c2.start()
                else:
                    c1.wait()
                    c2.wait()
                return carry

            lax.fori_loop(0, n, body, 0)

        @pl.when(s == 0)
        def _():
            fetch(0, 0, True)

        @pl.when(s + 1 < S)
        def _():
            fetch(s + 1, 1 - slot, True)

        fetch(s, slot, False)

        q0 = info_ref[s]
        qlen = info_ref[S + s]
        nch = info_ref[2 * S + s]
        qe = q0 + qlen

        # ---- dequantize this sequence's chunks into kv_scr (rows ordered (chunk, t, page)) ----
        def dq(c, carry):
            for t in range(PS):
                w = nope_buf[slot, pl.ds(c * C + t, CP, stride=PS), :]
                rw = rope_buf[slot, pl.ds(c * (CP * RS) + t // 4, CP, stride=RS), :]
                row = pl.multiple_of(c * C + t * CP, CP)
                kv_scr[pl.ds(row, CP), :] = _dequant(w, rw, t % 4)
            return carry

        lax.fori_loop(0, nch, dq, 0)

        def build_bias(tok, j):
            idx = topk_ref[pl.ds(tok, 1), :]                         # [1, K]
            valid = idx >= 0
            p = jnp.maximum(idx, 0)
            c = lax.shift_right_logical(p, C.bit_length() - 1)
            qq = p & (C - 1)
            pg = lax.shift_right_logical(qq, PS.bit_length() - 1)
            tk = qq & (PS - 1)
            pp = c * C + tk * CP + pg
            hi = jnp.where(valid, lax.shift_right_logical(pp, 7), -1)
            lo = pp & 127
            a = jnp.where(lax.broadcasted_iota(jnp.int32, (NHp, K), 0) == hi, 1.0, 0.0)
            b = jnp.where(lax.broadcasted_iota(jnp.int32, (128, K), 0) == lo, 1.0, 0.0)
            cnt = lax.dot_general(a.astype(jnp.bfloat16), b.astype(jnp.bfloat16), NT_DIMS,
                                  preferred_element_type=jnp.float32)  # [NHp, 128]
            cnt_scr[pl.ds(j * NHp, NHp), :] = jnp.where(cnt > 0.5, jnp.log(cnt), -jnp.inf)

        def chunk_bias(c, TQ):
            parts = []
            for jj in range(CH):
                row = c * CH + jj
                if TQ == 1:
                    parts.append(cnt_scr[pl.ds(row, 1), :])
                else:
                    parts.append(cnt_scr[pl.ds(row, TQ, stride=NHp), :])
            bias = parts[0] if CH == 1 else jnp.concatenate(parts, axis=1)   # [TQ, C]
            if TQ == 1:
                return jnp.broadcast_to(bias, (H, C))
            return jnp.concatenate(
                [jnp.broadcast_to(bias[t:t + 1], (H, C)) for t in range(TQ)], axis=0)

        def run_blocks(TQ, nblk):
            R = TQ * H

            def blk(bi, carry):
                tok0 = q0 + bi * TQ
                b0 = jnp.minimum(tok0, T - TQ)
                r0 = pl.multiple_of(b0 * H, 16)
                cq = pltpu.make_async_copy(q_hbm.at[pl.ds(r0, R)], q_v.at[pl.ds(0, R)], sem_io.at[0])
                cs = pltpu.make_async_copy(swa_hbm.at[pl.ds(r0, R)], swa_v.at[pl.ds(0, R)],
                                           sem_io.at[1])
                cq.start()
                cs.start()
                for j in range(TQ):
                    build_bias(b0 + j, j)
                st = stats_ref[pl.ds(r0, R), :]
                m0 = st[:, 0:1]
                l0 = st[:, 1:2]
                s0 = st[:, 2:3]
                m_scr[0:R, :] = m0
                cq.wait()

                def p1(c, carry):
                    kv_c = kv_scr[pl.ds(pl.multiple_of(c * C, C), C), :]
                    sc = lax.dot_general(q_v[0:R, :], kv_c, NT_DIMS,
                                         preferred_element_type=jnp.float32)
                    sc = sc + chunk_bias(c, TQ)
                    s_scr[c, 0:R, :] = sc
                    m_scr[0:R, :] = jnp.maximum(m_scr[0:R, :], jnp.max(sc, axis=1, keepdims=True))
                    return carry

                lax.fori_loop(0, nch, p1, 0)
                m = m_scr[0:R, :]
                e0 = jnp.exp(m0 - m)
                cs.wait()
                acc_scr[0:R, :] = swa_v[0:R, :].astype(jnp.float32) * (s0 * e0)
                l_scr[0:R, :] = l0 * e0

                def p2(c, carry):
                    kv_c = kv_scr[pl.ds(pl.multiple_of(c * C, C), C), :]
                    pr = jnp.exp(s_scr[c, 0:R, :] - m_scr[0:R, :])
                    l_scr[0:R, :] += jnp.sum(pr, axis=1, keepdims=True)
                    acc_scr[0:R, :] += jnp.dot(pr.astype(jnp.bfloat16), kv_c,
                                               preferred_element_type=jnp.float32)
                    return carry

                lax.fori_loop(0, nch, p2, 0)
                o_v[0:R, :] = (acc_scr[0:R, :] / l_scr[0:R, :]).astype(jnp.bfloat16)

                def out_copy(j):
                    tok = b0 + j
                    return pltpu.make_async_copy(o_v.at[pl.ds(j * H, H)],
                                                 out_hbm.at[pl.ds(pl.multiple_of(tok * H, 16), H)],
                                                 sem_io.at[2])

                oks = []
                for j in range(TQ):
                    tok = b0 + j
                    ok = jnp.logical_and(tok >= tok0, tok < qe)
                    oks.append(ok)

                    @pl.when(ok)
                    def _():
                        out_copy(j).start()
                for j in range(TQ):
                    @pl.when(oks[j])
                    def _():
                        out_copy(j).wait()
                return carry

            lax.fori_loop(0, nblk, blk, 0)

        if TQB > 1:
            @pl.when(qlen >= THR)
            def _():
                run_blocks(TQB, (qlen + TQB - 1) // TQB)

            @pl.when(jnp.logical_and(qlen > 0, qlen < THR))
            def _():
                run_blocks(1, qlen)
        else:
            @pl.when(qlen > 0)
            def _():
                run_blocks(1, qlen)

    return kernel


def _supported(q, cache_kv_nope, cache_kv_rope, topk_indices, page_indices, cu_q_lens):
    T, H, d = q.shape
    P, PS, w = cache_kv_nope.shape
    S = cu_q_lens.shape[0] - 1
    K = topk_indices.shape[1]
    if d != D or w != 128 or H % 16 or K % 128 or S < 1:
        return False
    if PS < 8 or PS > 32 or PS & (PS - 1):
        return False
    if page_indices.shape[0] % S:
        return False
    PPS = page_indices.shape[0] // S
    if PPS % CP:
        return False
    if cache_kv_rope.shape != (P, PS // 4, 128):
        return False
    return True


def _pallas_run(q, cache_kv_nope, cache_kv_rope, topk_indices, page_indices, cu_q_lens,
                distribution, attention_sinks, swa_accumulation, swa_l, swa_m):
    T, H, _ = q.shape
    P, PS, _ = cache_kv_nope.shape
    S = cu_q_lens.shape[0] - 1
    K = topk_indices.shape[1]
    PPS = page_indices.shape[0] // S
    NC = PPS // CP
    C = CP * PS
    RS = 8
    NH = NC * C // 128
    NHp = -(-NH // 16) * 16
    TQB = min(max(1, 256 // H), T)
    while TQB > 1 and (TQB * H) % 16:
        TQB -= 1
    THR = max(2, (TQB + 1) // 2)
    RMAX = max(TQB, 1) * H

    # Per-sequence metadata.
    cu = cu_q_lens.astype(jnp.int32)
    valid_seq = jnp.arange(S, dtype=jnp.int32) < distribution[2]
    q0 = cu[:-1]
    qlen = jnp.where(valid_seq, cu[1:] - cu[:-1], 0)
    tokmax = jnp.max(topk_indices, axis=1)
    t = jnp.arange(T, dtype=jnp.int32)
    inseq = (t[None, :] >= q0[:, None]) & (t[None, :] < (q0 + qlen)[:, None])
    seqmax = jnp.max(jnp.where(inseq, tokmax[None, :], -1), axis=1)
    nch = jnp.clip((seqmax + C) // C, 0, NC)
    npg = jnp.minimum(nch * CP, PPS)
    info = jnp.concatenate([q0, qlen, nch, npg]).astype(jnp.int32)

    # Fold the SWA state and the sink into (M0, L0, s0) per row.
    sinks = attention_sinks.astype(jnp.float32)[None, :]
    m0 = jnp.maximum(swa_m, sinks)
    s0 = jnp.exp(swa_m - m0)
    l0 = swa_l * s0 + jnp.exp(sinks - m0)
    stats = jnp.stack([m0, l0, s0], axis=-1).reshape(T * H, 3)

    q2 = q.reshape(T * H, D)
    swa2 = swa_accumulation.reshape(T * H, D)

    kernel = _make_kernel(S=S, T=T, H=H, K=K, PS=PS, PPS=PPS, NC=NC, C=C, RS=RS, NHp=NHp,
                          TQB=TQB, THR=THR)
    any_spec = pl.BlockSpec(memory_space=pl.ANY)
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=2,
        grid=(S,),
        in_specs=[
            pl.BlockSpec((T, K), lambda s, *_: (0, 0)),
            pl.BlockSpec((T * H, 3), lambda s, *_: (0, 0)),
            any_spec, any_spec, any_spec, any_spec,
        ],
        out_specs=any_spec,
        scratch_shapes=[
            pltpu.VMEM((2, PPS * PS, 128), jnp.int32),       # nope_buf
            pltpu.VMEM((2, PPS * RS, 128), jnp.int32),       # rope_buf
            pltpu.VMEM((PPS * PS, D), jnp.bfloat16),         # kv_scr
            pltpu.VMEM((NC, RMAX, C), jnp.float32),          # s_scr
            pltpu.VMEM((RMAX, D), jnp.float32),              # acc
            pltpu.VMEM((RMAX, D), jnp.bfloat16),             # q_v
            pltpu.VMEM((RMAX, D), jnp.bfloat16),             # swa_v
            pltpu.VMEM((RMAX, D), jnp.bfloat16),             # o_v
            pltpu.VMEM((max(TQB, 1) * NHp, 128), jnp.float32),  # cnt_scr
            pltpu.VMEM((RMAX, 1), jnp.float32),              # m
            pltpu.VMEM((RMAX, 1), jnp.float32),              # l
            pltpu.SemaphoreType.DMA((2, 2)),
            pltpu.SemaphoreType.DMA((3,)),
        ],
    )
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    out = pl.pallas_call(
        kernel,
        grid_spec=grid_spec,
        out_shape=jax.ShapeDtypeStruct((T * H, D), jnp.bfloat16),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",),
                                             vmem_limit_bytes=48 * 1024 * 1024),
        **kwargs,
    )(page_indices.astype(jnp.int32), info, topk_indices.astype(jnp.int32), stats, q2, swa2,
      cache_kv_nope, cache_kv_rope)
    return out.reshape(T, H, D)


def run(q, cache_kv_nope, cache_kv_rope, topk_indices, page_indices, cu_q_lens, distribution,
        attention_sinks, swa_accumulation, swa_l, swa_m):
    args = (q, cache_kv_nope, cache_kv_rope, topk_indices, page_indices, cu_q_lens, distribution,
            attention_sinks, swa_accumulation, swa_l, swa_m)
    if _supported(q, cache_kv_nope, cache_kv_rope, topk_indices, page_indices, cu_q_lens):
        return _pallas_run(*args)
    return _xla_run(*args)

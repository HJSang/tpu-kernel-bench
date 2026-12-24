"""Fused GDN decode/prefill with causal-conv state: one Pallas TPU kernel, grid over state slots.

Every grid step owns one cache slot: it streams the slot's recurrent/conv state in and out exactly once
(untouched slots are copied), and if a request maps to the slot it runs the convolution, SiLU, L2 norm,
gates and the delta-rule update right there.  Decode requests (length 1) use an exact f32 VPU update;
longer requests use a chunked (WY / UT-transform) formulation on the MXU with split-bf16 precision.
"""

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

F32 = jnp.float32
BF16 = jnp.bfloat16
CH = 64          # prefill chunk length
ROW_ALIGN = 16   # row alignment of dynamic windows (bf16 sublane packing)


def _dot(a, b):
    return jnp.dot(a, b, preferred_element_type=F32)


def _dot_t(a, b):  # a @ b.T
    return lax.dot_general(a, b, (((1,), (1,)), ((), ())), preferred_element_type=F32)


def _split2(x):
    hi = x.astype(BF16)
    lo = (x - hi.astype(F32)).astype(BF16)
    return hi, lo


def _split3(x):
    hi = x.astype(BF16)
    r = x - hi.astype(F32)
    mid = r.astype(BF16)
    lo = (r - mid.astype(F32)).astype(BF16)
    return hi, mid, lo


def _mm(a, b):
    """f32 matmul as three bf16 MXU passes (~2^-16 relative error)."""
    ah, al = _split2(a)
    bh, bl = _split2(b)
    return _dot(ah, bh) + (_dot(ah, bl) + _dot(al, bh))


def _mm1(a, b):
    return _dot(a.astype(BF16), b.astype(BF16))


def _mm_t(a, b):
    ah, al = _split2(a)
    bh, bl = _split2(b)
    return _dot_t(ah, bh) + (_dot_t(ah, bl) + _dot_t(al, bh))


def _sel(p, x):
    """Exact p @ x for a 0/1 bf16 matrix p with at most one 1 per row, x f32."""
    h, m, l = _split3(x)
    return (_dot(p, h) + _dot(p, m)) + _dot(p, l)


def _transpose(eye, x):
    """Exact x.T via the MXU: eye is a bf16 identity of size x.shape[1]."""
    h, m, l = _split3(x)
    return (_dot_t(eye, h) + _dot_t(eye, m)) + _dot_t(eye, l)


def _iota(shape, dim):
    return lax.broadcasted_iota(jnp.int32, shape, dim)


def _sigmoid(x):
    return 1.0 / (1.0 + jnp.exp(-x))


def _softplus(x):
    return jnp.maximum(x, 0.0) + jnp.log(1.0 + jnp.exp(-jnp.abs(x)))


def _l2n(x, scale):
    return x * (scale / jnp.sqrt(jnp.sum(x * x, axis=1, keepdims=True) + 1e-6))


def _window(lo, wr, total):
    """Static window size and dynamic aligned start covering rows from `lo`."""
    if total % ROW_ALIGN != 0 or total < wr:
        return total, 0
    w0 = jnp.maximum(lo, 0) & (-ROW_ALIGN)
    w0 = jnp.minimum(w0, total - wr)
    return wr, pl.multiple_of(w0, ROW_ALIGN)


def _kernel(s2r_ref, qsl_ref, hin_ref,
            qkv_ref, ba_ref, prm_ref, hp_ref, cs_ref, rs_ref,
            o_ref, ncs_ref, nrs_ref,
            q_s, k_s, kt_s, kk_s, qk_s, v_s, ob_s,
            *, T, TO, D, n_kq, n_v, NVP):
    dk = 128
    Kd = n_kq * dk
    rep = n_v // n_kq
    W = n_v * dk
    qscale = dk ** -0.5
    j = pl.program_id(0)

    @pl.when(j == 0)
    def _():
        o_ref[...] = jnp.zeros(o_ref.shape, o_ref.dtype)

    rq_raw = s2r_ref[j]
    rq = jnp.maximum(rq_raw, 0)
    start = qsl_ref[rq]
    L = qsl_ref[rq + 1] - start
    hin = hin_ref[rq]

    def init_mask(shape):
        return jnp.broadcast_to(hin, shape) > 0

    @pl.when(rq_raw < 0)
    def _():
        nrs_ref[...] = rs_ref[...]
        ncs_ref[...] = cs_ref[...]

    w_rows = [prm_ref[t:t + 1, :] for t in range(4)]
    bias = prm_ref[4:5, :]
    neg_ea = hp_ref[0:1, :]
    dtb = hp_ref[1:2, :]

    def gates(ba):
        beta = _sigmoid(ba[:, :NVP])
        g = neg_ea[:, NVP:] * _softplus(ba[:, NVP:] + dtb[:, NVP:])
        return beta, g

    # ------------------------------------------------------------------ decode (length 1)
    @pl.when((rq_raw >= 0) & (L == 1))
    def _():
        r = start
        wr, w0 = _window(r, ROW_ALIGN, T)
        x = jnp.sum(jnp.where(_iota((wr, D), 0) == (r - w0),
                              qkv_ref[pl.ds(w0, wr), :].astype(F32), 0.0), axis=0, keepdims=True)
        ba = jnp.sum(jnp.where(_iota((wr, 2 * NVP), 0) == (r - w0),
                               ba_ref[pl.ds(w0, wr), :].astype(F32), 0.0), axis=0, keepdims=True)
        hist = jnp.where(init_mask((3, D)), cs_ref[0], 0.0)              # [3, D]
        h0, h1, h2 = hist[0:1], hist[1:2], hist[2:3]
        conv = bias + w_rows[0] * h0 + w_rows[1] * h1 + w_rows[2] * h2 + w_rows[3] * x
        act = conv * _sigmoid(conv)
        row3 = _iota((3, D), 0)
        ncs_ref[0] = jnp.where(row3 == 0, h1, jnp.where(row3 == 1, h2, x))

        beta, g = gates(ba)
        dec = jnp.exp(g)
        qs = [_l2n(act[:, i * dk:(i + 1) * dk], qscale) for i in range(n_kq)]
        ks = [_l2n(act[:, Kd + i * dk:Kd + (i + 1) * dk], 1.0) for i in range(n_kq)]
        rp = max(8, -(-2 * n_kq // 8) * 8)
        rowy = _iota((rp, dk), 0)
        y = jnp.zeros((rp, dk), F32)
        for idx, piece in enumerate(qs + ks):
            y = jnp.where(rowy == idx, piece, y)
        eye = (_iota((dk, dk), 0) == _iota((dk, dk), 1)).astype(BF16)
        cols = _transpose(eye, y)                                         # [128, rp]
        outs = []
        for i in range(n_kq):
            qb = jnp.broadcast_to(cols[:, i:i + 1], (dk, dk))
            kb = jnp.broadcast_to(cols[:, n_kq + i:n_kq + i + 1], (dk, dk))
            for rr in range(rep):
                h = i * rep + rr
                s = jnp.where(init_mask((dk, dk)), rs_ref[0, h], 0.0)
                ks_row = jnp.sum(s * kb, axis=0, keepdims=True)
                bh = beta[:, h:h + 1]
                dh = dec[:, h:h + 1]
                v = act[:, 2 * Kd + h * dk:2 * Kd + (h + 1) * dk]
                vnew = bh * (v - dh * ks_row)
                snew = dh * s + kb * vnew
                nrs_ref[0, h] = snew
                outs.append(jnp.sum(snew * qb, axis=0, keepdims=True))
        orow = jnp.concatenate(outs, axis=1).astype(o_ref.dtype)        # [1, W]
        wro, w0o = _window(r, ROW_ALIGN, TO)
        old = o_ref[pl.ds(w0o, wro), :]
        o_ref[pl.ds(w0o, wro), :] = jnp.where(_iota((wro, W), 0) == (r - w0o), orow, old)

    # ------------------------------------------------------------------ prefill (length >= 2)
    @pl.when((rq_raw >= 0) & (L >= 2))
    def _():
        hist = jnp.where(init_mask((3, D)), cs_ref[0], 0.0)              # [3, D]
        # new conv state: last three rows of [hist; x]
        wr, w0 = _window(start + L - 3, 2 * ROW_ALIGN, T)
        pc = ((w0 + _iota((8, wr), 1)) == (start + L - 3 + _iota((8, wr), 0))).astype(BF16)
        xl = _dot(pc, qkv_ref[pl.ds(w0, wr), :])                          # rows 0..2 exact
        row3 = _iota((3, D), 0)
        long3 = jnp.broadcast_to(L, (1, D)) >= 3
        ncs_ref[0] = jnp.where(row3 == 0, jnp.where(long3, xl[0:1], hist[2:3]),
                               jnp.where(row3 == 1, xl[1:2], xl[2:3]))

        nrs_ref[0] = jnp.where(init_mask((n_v, dk, dk)), rs_ref[0], 0.0)

        eye = (_iota((dk, dk), 0) == _iota((dk, dk), 1)).astype(BF16)
        eyev = (_iota((NVP, NVP), 0) == _iota((NVP, NVP), 1)).astype(BF16)
        ri = _iota((CH, CH), 0)
        ci = _iota((CH, CH), 1)
        ltri = (ci <= ri).astype(BF16)
        causal = ci <= ri
        strict = ci < ri
        eye_c = (ci == ri).astype(F32)
        n_chunks = (L + CH - 1) // CH

        # history correction rows (only used by chunk 0): row i gets w[3-o] * hist[3+i-o] for o > i
        corr = jnp.zeros((8, D), F32)
        row8 = _iota((8, D), 0)
        for i in range(3):
            acc = jnp.zeros((1, D), F32)
            for o in range(i + 1, 4):
                acc = acc + w_rows[3 - o] * hist[3 + i - o:4 + i - o]
            corr = jnp.where(row8 == i, acc, corr)

        def chunk(c, carry):
            base = start + c * CH
            nval = jnp.minimum(CH, L - c * CH)
            def valid(width):
                return _iota((CH, width), 0) < nval
            wr, w0 = _window(base - 3, CH + 2 * ROW_ALIGN, T)
            win = qkv_ref[pl.ds(w0, wr), :]
            pi = _iota((CH, wr), 0)
            pj = _iota((CH, wr), 1)
            conv = jnp.broadcast_to(bias, (CH, D))
            for o in range(4):
                p = (((w0 + pj) == (base + pi - o)) & ((c * CH + pi - o) >= 0)).astype(BF16)
                conv = conv + w_rows[3 - o] * _dot(p, win)
            first = jnp.where(c == 0, 1.0, 0.0)
            conv = jnp.concatenate([conv[:8] + first * corr, conv[8:]], axis=0)
            act = conv * _sigmoid(conv)

            wrb, w0b = _window(base, CH + ROW_ALIGN, T)
            pb = ((w0b + _iota((CH, wrb), 1)) == (base + _iota((CH, wrb), 0))).astype(BF16)
            ba = _dot(pb, ba_ref[pl.ds(w0b, wrb), :])
            beta, g = gates(ba)
            beta = jnp.where(valid(NVP), beta, 0.0)
            g = jnp.where(valid(NVP), g, 0.0)
            h, m, l = _split3(g)
            gc = (_dot(ltri, h) + _dot(ltri, m)) + _dot(ltri, l)          # [CH, NVP] cumsum
            gt = _transpose(eyev, gc)                                     # [NVP, CH]

            for i in range(n_kq):
                qn = jnp.where(valid(dk), _l2n(act[:, i * dk:(i + 1) * dk], qscale), 0.0)
                kn = jnp.where(valid(dk), _l2n(act[:, Kd + i * dk:Kd + (i + 1) * dk], 1.0), 0.0)
                q_s[i] = qn
                k_s[i] = kn
                kt_s[i] = _transpose(eye, kn)                             # [128, CH]
                kk_s[i] = _mm_t(kn, kn)
                qk_s[i] = _mm_t(qn, kn)
            for hh in range(n_v):
                v_s[hh] = jnp.where(valid(dk), act[:, 2 * Kd + hh * dk:2 * Kd + (hh + 1) * dk], 0.0)

            lane = _iota((CH, NVP), 1)
            srow = _iota((NVP, CH), 0)

            def head(h, kq):
                kn = k_s[kq]
                qn = q_s[kq]
                bcol = jnp.sum(jnp.where(lane == h, beta, 0.0), axis=1, keepdims=True)   # [CH,1]
                gcol = jnp.sum(jnp.where(lane == h, gc, 0.0), axis=1, keepdims=True)     # [CH,1]
                grow = jnp.sum(jnp.where(srow == h, gt, 0.0), axis=0, keepdims=True)     # [1,CH]
                glast = grow[:, CH - 1:CH]
                dmat = jnp.where(causal, jnp.exp(jnp.minimum(gcol - grow, 0.0)), 0.0)
                a = jnp.where(strict, bcol * dmat * kk_s[kq], 0.0)
                # (I + a)^-1 = prod_j (I + (-a)^(2^j))
                pw = -a
                tinv = eye_c + pw
                span = 2
                while span < CH:
                    pw = _mm1(pw, pw)
                    tinv = tinv + _mm1(tinv, pw)
                    span *= 2
                mq = qk_s[kq] * dmat
                s = nrs_ref[0, h]
                kq_s = _mm(jnp.concatenate([kn, qn], axis=0), s)          # [2CH, 128]
                gam = jnp.exp(gcol)
                rhs = bcol * (v_s[h] - gam * kq_s[:CH])
                u = _mm(tinv, rhs)
                ob_s[h] = gam * kq_s[CH:] + _mm(mq, u)
                kpt = kt_s[kq] * jnp.exp(glast - grow)                    # [128, CH]
                nrs_ref[0, h] = jnp.exp(glast) * s + _mm(kpt, u)

            def kq_body(kq, cr):
                for rr in range(rep):
                    head(kq * rep + rr, kq)
                return cr

            lax.fori_loop(0, n_kq, kq_body, 0, unroll=n_kq <= 2)

            o_chunk = jnp.concatenate([ob_s[hh] for hh in range(n_v)], axis=1).astype(BF16)
            wro, w0o = _window(base, CH + ROW_ALIGN, TO)
            oj = _iota((wro, CH), 0) + w0o
            oi = _iota((wro, CH), 1)
            pt = ((oj == base + oi) & (oi < nval)).astype(BF16)
            placed = _dot(pt, o_chunk).astype(o_ref.dtype)                # [wro, W]
            orow = _iota((wro, W), 0) + w0o
            keep = (orow >= base) & (orow < base + nval)
            o_ref[pl.ds(w0o, wro), :] = jnp.where(keep, placed, o_ref[pl.ds(w0o, wro), :])
            return carry

        lax.fori_loop(0, n_chunks, chunk, 0)


def run(qkv, b, a, conv_state, recurrent_state, conv_weight, conv_bias,
        a_log, dt_bias, query_start_loc, state_indices, distribution, seq_lens):
    T, D = qkv.shape
    R = state_indices.shape[0]
    NS, n_v, dk, dv = recurrent_state.shape
    assert dk == 128 and dv == 128 and conv_weight.shape[-1] == 4
    n_kq = (D - n_v * dv) // (2 * dk)
    W = n_v * dv
    NVP = -(-n_v // 128) * 128

    qsl = query_start_loc.astype(jnp.int32)
    lens = qsl[1:] - qsl[:-1]
    ridx = jnp.arange(R, dtype=jnp.int32)
    valid = (ridx < distribution[2]) & (lens > 0)
    s2r = jnp.full((NS,), -1, jnp.int32).at[state_indices].set(jnp.where(valid, ridx, -1))
    hin = ((seq_lens - lens) > 0).astype(jnp.int32)

    prm = jnp.concatenate([conv_weight[:, 0, :].T.astype(F32), conv_bias[None, :].astype(F32),
                           jnp.zeros((3, D), F32)], axis=0)
    # Row-pad the token-indexed inputs so every dynamic window is 16-row aligned and >= the chunk window.
    TP = T if (T % ROW_ALIGN == 0 and T >= CH + 2 * ROW_ALIGN) else max(-(-T // ROW_ALIGN) * ROW_ALIGN,
                                                                       CH + 2 * ROW_ALIGN)
    ba = jnp.zeros((TP, 2 * NVP), BF16)
    ba = ba.at[:T, :n_v].set(b.astype(BF16)).at[:T, NVP:NVP + n_v].set(a.astype(BF16))
    qkv_p = qkv if TP == T else jnp.pad(qkv, ((0, TP - T), (0, 0)))
    hp = jnp.zeros((8, 2 * NVP), F32)
    hp = hp.at[0, NVP:NVP + n_v].set(-jnp.exp(a_log.astype(F32)))
    hp = hp.at[1, NVP:NVP + n_v].set(dt_bias.astype(F32))

    kern = functools.partial(_kernel, T=TP, TO=T, D=D, n_kq=n_kq, n_v=n_v, NVP=NVP)
    const2 = lambda j, *_: (0, 0)
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=3,
        grid=(NS,),
        in_specs=[
            pl.BlockSpec((TP, D), const2),
            pl.BlockSpec((TP, 2 * NVP), const2),
            pl.BlockSpec((8, D), const2),
            pl.BlockSpec((8, 2 * NVP), const2),
            pl.BlockSpec((1, 3, D), lambda j, *_: (j, 0, 0)),
            pl.BlockSpec((1, n_v, dk, dv), lambda j, *_: (j, 0, 0, 0)),
        ],
        out_specs=[
            pl.BlockSpec((T, W), const2),
            pl.BlockSpec((1, 3, D), lambda j, *_: (j, 0, 0)),
            pl.BlockSpec((1, n_v, dk, dv), lambda j, *_: (j, 0, 0, 0)),
        ],
        scratch_shapes=[
            pltpu.VMEM((n_kq, CH, dk), F32),
            pltpu.VMEM((n_kq, CH, dk), F32),
            pltpu.VMEM((n_kq, dk, CH), F32),
            pltpu.VMEM((n_kq, CH, CH), F32),
            pltpu.VMEM((n_kq, CH, CH), F32),
            pltpu.VMEM((n_v, CH, dv), F32),
            pltpu.VMEM((n_v, CH, dv), F32),
        ],
    )
    extra = {}
    if jax.default_backend() != "tpu":
        extra["interpret"] = pltpu.InterpretParams()
    out, ncs, nrs = pl.pallas_call(
        kern,
        grid_spec=grid_spec,
        out_shape=[
            jax.ShapeDtypeStruct((T, W), qkv.dtype),
            jax.ShapeDtypeStruct(conv_state.shape, conv_state.dtype),
            jax.ShapeDtypeStruct(recurrent_state.shape, recurrent_state.dtype),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=60 * 1024 * 1024,
        ),
        **extra,
    )(s2r, qsl, hin, qkv_p, ba, prm, hp,
      conv_state.astype(F32), recurrent_state.astype(F32))
    return out, ncs, nrs

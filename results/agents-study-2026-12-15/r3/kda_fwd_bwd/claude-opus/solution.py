"""KDA forward + VJP: loop-free chunked (WY-style) formulation in plain JAX, differentiated by jax.vjp.

Each (segment slot, head, batch) pair is an independent "problem": tokens outside the slot become identity
steps (decay 1, key/query/beta 0).  Time is split into chunks of C=32; intra-chunk matrices are computed as
dense [T,T] block-diagonal masked matmuls per problem (batch = problems, not problems*chunks), with the
pairwise decay factored around the chunk midpoint (factors within e^+-80; overflowing off-block entries are
discarded by `where`).  (I+L)^-1 by repeated squaring; the short inter-chunk recurrence S' = A S + B is
unrolled.  All dots in f32 (HIGHEST, or HIGH for the squarings).
"""
import functools

import jax
import jax.numpy as jnp

_LOWER_BOUND = -5.0
_C = 32
_HI = jax.lax.Precision.HIGHEST

_mm = functools.partial(jnp.einsum, precision=_HI, preferred_element_type=jnp.float32)
# bf16x3 for the dense block-diagonal (I+L)^-1 squarings (the largest dots; entries |L| <= 1).
_mm_hi = functools.partial(jnp.einsum, precision=jax.lax.Precision.HIGH, preferred_element_type=jnp.float32)


def _forward(q, k, v, g, beta, state0, a_log, bias, seg):
    # q,k,g: [H,B,T,K] f32; v: [H,B,T,V]; beta: [H,B,T]; state0: [B,N,H,K,V]; seg: [B,T]
    heads, batch, time, kd = q.shape
    vd = v.shape[-1]
    nseg = state0.shape[1]
    C = _C
    tp = -(-time // C) * C
    nc = tp // C
    P = nseg * heads * batch

    qn = q * jax.lax.rsqrt(jnp.sum(q * q, -1, keepdims=True) + 1e-6) * (kd ** -0.5)
    kn = k * jax.lax.rsqrt(jnp.sum(k * k, -1, keepdims=True) + 1e-6)
    z = jnp.exp(a_log).reshape(heads, 1, 1, 1) * (g + bias.reshape(heads, 1, 1, kd))
    logd = _LOWER_BOUND * jax.nn.sigmoid(z)

    slots = jnp.arange(1, nseg + 1, dtype=seg.dtype)
    m = (seg[None, :, :] == slots[:, None, None])[:, None]  # [N,1,B,T]
    m4 = m[..., None]

    def expand(x, mask):
        y = jnp.where(mask, x[None], 0.0)
        pad = [(0, 0)] * y.ndim
        pad[3] = (0, tp - time)
        y = jnp.pad(y, pad)
        return y.reshape(P, tp, *y.shape[4:])

    qe = expand(qn, m4)
    ke = expand(kn, m4)
    lde = expand(logd, m4)
    be = expand(beta, m)  # [P,tp]
    ve = jnp.pad(v, [(0, 0), (0, 0), (0, tp - time), (0, 0)]).reshape(heads * batch, tp, vd)
    ve = jnp.broadcast_to(ve[None], (nseg,) + ve.shape).reshape(P, tp, vd)

    # chunk-local inclusive cumulative log decay
    G = jnp.cumsum(lde.reshape(P, nc, C, kd), axis=2)
    mid = C // 2 - 1
    Gm = jnp.broadcast_to(G[:, :, mid:mid + 1], G.shape).reshape(P, tp, kd)
    GC = jnp.broadcast_to(G[:, :, C - 1:C], G.shape).reshape(P, tp, kd)
    G = G.reshape(P, tp, kd)
    epos = jnp.exp(G - Gm)
    eneg = jnp.exp(Gm - G)
    kneg = ke * eneg

    tt = jnp.arange(tp)
    ch = tt // C
    same = ch[:, None] == ch[None, :]
    strict = same & (tt[:, None] > tt[None, :])
    incl = same & (tt[:, None] >= tt[None, :])
    bcol = be[:, None, :]
    L = jnp.where(strict, _mm("pik,pjk->pij", ke * epos, kneg), 0.0) * bcol
    M = jnp.where(incl, _mm("pik,pjk->pij", qe * epos, kneg), 0.0) * bcol

    # (I + L)^-1 = prod_k (I + N^(2^k)), N = -L nilpotent of order C (block diagonal).
    eye = jnp.eye(tp, dtype=jnp.float32)
    Np = -L
    Tinv = eye + Np
    p = 2
    while p < C:
        Np = _mm_hi("pij,pjk->pik", Np, Np)
        Tinv = Tinv + _mm_hi("pij,pjk->pik", Tinv, Np)
        p *= 2

    eG = jnp.exp(G)
    Kc = ke * jnp.exp(GC - G) * be[..., None]
    U = _mm("pij,pjv->piv", Tinv, ve)
    W = _mm("pij,pjk->pik", Tinv, ke * eG)

    oh = (ch[:, None] == jnp.arange(nc)[None, :]).astype(jnp.float32)  # [tp,nc]
    blk = lambda x: x[:, :, None, :] * oh[None, :, :, None]  # [P,tp,nc,X]
    Kc_blk = blk(Kc)
    eGC = jnp.exp(G.reshape(P, nc, C, kd)[:, :, C - 1])  # [P,nc,K]
    A = eGC[..., None] * jnp.eye(kd, dtype=jnp.float32) - _mm("ptck,ptl->pckl", Kc_blk, W)
    B = _mm("ptck,ptv->pckv", Kc_blk, U)

    s0 = jnp.transpose(state0, (1, 2, 0, 3, 4)).reshape(P, kd, vd)
    s = s0
    before = []
    for c in range(nc):
        before.append(s)
        s = _mm("pkl,plv->pkv", A[:, c], s) + B[:, c]
    s_before = jnp.stack(before, axis=1)  # [P,nc,K,V]
    final = s

    R = U - _mm("ptck,pckv->ptv", blk(W), s_before)
    O = _mm("ptck,pckv->ptv", blk(qe * eG), s_before) + _mm("pij,pjv->piv", M, R)
    O = O.reshape(nseg, heads, batch, tp, vd)[:, :, :, :time].sum(0)
    final = jnp.transpose(final.reshape(nseg, heads, batch, kd, vd), (2, 0, 1, 3, 4))
    return O, final


def run(query, key, value, gate, beta, initial_state, a_log, delta_time_bias,
        segment_ids, dout, dfinal_state):
    f32 = jnp.float32
    args = (query.astype(f32), key.astype(f32), value.astype(f32), gate.astype(f32), beta.astype(f32),
            initial_state.astype(f32), a_log.astype(f32), delta_time_bias.astype(f32))
    fwd = lambda *a: _forward(*a, segment_ids)
    (out, final), vjp = jax.vjp(fwd, *args)
    grads = vjp((dout.astype(f32), dfinal_state.astype(f32)))
    mask = (segment_ids > 0)
    dq, dk, dv, dg, db, ds, da, dbias = grads
    m4 = mask[None, :, :, None]
    return (out.astype(query.dtype), final,
            (dq * m4).astype(query.dtype), (dk * m4).astype(key.dtype), (dv * m4).astype(value.dtype),
            (dg * m4).astype(gate.dtype), (db * mask[None]).astype(beta.dtype),
            ds, da, dbias)

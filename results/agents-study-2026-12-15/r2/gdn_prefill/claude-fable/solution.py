"""Gated DeltaNet prefill as a chunked (C=64) scan built from MXU matmuls.

Per chunk and value head, with S0 the state at the chunk start, gc the in-chunk cumulative log decay:
    (I + diag(beta) L) Delta = diag(beta) (V - diag(exp(gc)) K S0),  L[i,j] = exp(gc_i-gc_j) k_i.k_j (j<i)
    S_end = exp(gc_end) S0 + Khat^T Delta,   out = diag(exp(gc)) Q S0 + Aqk Delta   (Aqk includes j == i)
With Tm = (I + diag(beta) L)^-1 diag(beta), W = Tm diag(exp(gc)) K and U = Tm V are state independent, so
    [S_end; out] = P S0 + Z,  P = [exp(gc_end) I; exp(gc) Q] - [Khat^T; Aqk] W,  Z = [Khat^T; Aqk] U.
P and Z are built for every chunk at once; only `P S0 + Z` is sequential (one matmul per chunk).

The unit-lower-triangular inverse uses exact recursive block doubling (block sizes 1, 2, 4, ... 32).
Every matmul runs on the MXU with bf16 operands and float32 accumulation; each float32 operand is split
into a bf16 high part and a bf16 residual and the three terms hi*hi + hi*lo + lo*hi are folded into ONE
product by tripling the contracted axis, so products keep ~16 operand bits and the carried state, its
accumulation and all elementwise arithmetic stay float32.
"""
import functools
import math

import jax
import jax.numpy as jnp
import numpy as np

EPS = 1e-6
F32 = jnp.float32
BF16 = jnp.bfloat16
CHUNK = 64


def _split(x):
    hi = x.astype(BF16)
    lo = (x - hi.astype(F32)).astype(BF16)
    return hi, lo


def _lhs(x, axis=-1):
    """Left operand, tripled along its contracted axis: [hi, hi, lo]."""
    hi, lo = _split(x)
    return jnp.concatenate([hi, hi, lo], axis=axis)


def _rhs(x, axis=-2):
    """Right operand, tripled along its contracted axis: [hi, lo, hi]."""
    hi, lo = _split(x)
    return jnp.concatenate([hi, lo, hi], axis=axis)


def _mm(spec, a, b):
    """One bf16 MXU product with float32 accumulation: hi*hi + hi*lo + lo*hi of the float32 operands."""
    return jnp.einsum(spec, a, b, preferred_element_type=F32)


def _l2norm(x):
    return x * jax.lax.rsqrt(jnp.sum(x * x, axis=-1, keepdims=True) + EPS)


def _chunks(x, nc, c):
    """[B, nc*c, H, ...] -> [nc, B, H, c, ...]."""
    b, _, h = x.shape[:3]
    x = x.reshape((b, nc, c, h) + x.shape[3:])
    perm = (1, 0, 3, 2) + tuple(range(4, x.ndim))
    return jnp.transpose(x, perm)


def run(q, k, v, beta, g, initial_state):
    B, T, HK, D = k.shape
    HV = v.shape[2]
    R = HV // HK
    C = CHUNK
    NC = -(-T // C)
    pad = NC * C - T
    if pad:  # zero k/q/v/beta/g tokens leave the state untouched
        q, k, v, beta, g = (jnp.pad(x, ((0, 0), (0, pad)) + ((0, 0),) * (x.ndim - 2))
                            for x in (q, k, v, beta, g))

    qn = _l2norm(_chunks(q, NC, C).astype(F32)) * F32(1.0 / math.sqrt(D))   # [NC,B,HK,C,D]
    kn = _l2norm(_chunks(k, NC, C).astype(F32))                             # [NC,B,HK,C,D]
    vv = _chunks(v, NC, C).reshape(NC, B, HK, R, C, D)                      # bf16, exact
    bt = _chunks(beta.astype(F32), NC, C).reshape(NC, B, HK, R, C)
    gg = _chunks(g.astype(F32), NC, C).reshape(NC, B, HK, R, C)

    idx = np.arange(C)
    low = idx[:, None] >= idx[None, :]
    gc = jnp.sum(jnp.where(low, gg[..., None, :], F32(0)), axis=-1)          # in-chunk cumulative log decay
    strict = idx[:, None] > idx[None, :]
    eye_c = np.eye(C, dtype=np.float32)

    # Pairwise decay exp(gc_i - gc_j) for j <= i (never above 1; the unused half is selected away).
    dec = jnp.where(low, jnp.exp(gc[..., :, None] - gc[..., None, :]), F32(0))   # [NC,B,HK,R,C,C]
    gam = jnp.exp(gc)                                                        # [NC,B,HK,R,C]
    gam_end = gam[..., -1]
    to_end = jnp.exp(gc[..., -1:] - gc)

    k_r = _rhs(kn, axis=-1)
    gkk = _mm("...ik,...jk->...ij", _lhs(kn), k_r)                           # [NC,B,HK,C,C]
    gqk = _mm("...ik,...jk->...ij", _lhs(qn), k_r)
    lm = jnp.where(strict, gkk[:, :, :, None] * dec, F32(0)) * bt[..., :, None]
    aqk = gqk[:, :, :, None] * dec                                           # [NC,B,HK,R,C,C]

    # X = (I + lm)^-1 by block doubling: inv([[A,0],[E,F]]) = [[Ai,0],[-Fi E Ai, Fi]].
    s = 1
    x = eye_c - jnp.where((idx[:, None] // 2 == idx[None, :] // 2) & strict, lm, F32(0))
    s = 2
    while s < C:
        m = ((idx[:, None] // (2 * s) == idx[None, :] // (2 * s))
             & (idx[:, None] % (2 * s) >= s) & (idx[None, :] % (2 * s) < s))
        y = _mm("...ij,...jk->...ik", _lhs(jnp.where(m, lm, F32(0))), _rhs(x))
        x = x - _mm("...ij,...jk->...ik", _lhs(x), _rhs(y))
        s *= 2
    tm = x * bt[..., None, :]                                                # X diag(beta)

    # W | U = Tm [diag(gam) K | V]
    gk = gam[..., None] * kn[:, :, :, None]                                  # [NC,B,HK,R,C,D]
    gk_h, gk_l = _split(gk)
    rhs_h = jnp.concatenate([gk_h, vv], axis=-1)
    rhs_l = jnp.concatenate([gk_l, jnp.zeros_like(vv)], axis=-1)             # v is exact in bf16
    rhs = jnp.concatenate([rhs_h, rhs_l, rhs_h], axis=-2)
    wu = _mm("...ij,...jk->...ik", _lhs(tm), rhs)                            # [NC,B,HK,R,C,2D]

    # [Khat^T; Aqk] (W | U)
    khat_t = jnp.swapaxes(to_end[..., None] * kn[:, :, :, None], -1, -2)     # [NC,B,HK,R,D,C]
    lhs = jnp.concatenate([khat_t, aqk], axis=-2)                            # [NC,B,HK,R,D+C,C]
    pz = _mm("...ij,...jk->...ik", _lhs(lhs), _rhs(wu))                      # [NC,B,HK,R,D+C,2D]
    top = gam_end[..., None, None] * np.eye(D, dtype=np.float32)             # [NC,B,HK,R,D,D]
    bot = gam[..., None] * qn[:, :, :, None]                                 # [NC,B,HK,R,C,D]
    p = jnp.concatenate([top, bot], axis=-2) - pz[..., :D]
    z = pz[..., D:]
    p3 = _lhs(p.reshape(NC, B, HV, D + C, D))                                # [NC,B,HV,D+C,3D] bf16
    z = z.reshape(NC, B, HV, D + C, D)

    def step(state, xs):
        pc, zc = xs
        y = _mm("...ij,...jk->...ik", pc, _rhs(state)) + zc
        return y[..., :D, :], y[..., D:, :].astype(BF16)

    final_state, out = jax.lax.scan(step, initial_state.astype(F32), (p3, z))
    out = jnp.transpose(out, (1, 0, 3, 2, 4)).reshape(B, NC * C, HV, D)      # [NC,B,HV,C,D] -> [B,T,HV,D]
    if pad:
        out = out[:, :T]
    return out, final_state

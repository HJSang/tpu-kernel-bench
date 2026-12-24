"""Gated DeltaNet prefill in chunked (block forward-substitution) form, float32 throughout.

Per value head and chunk of C tokens (c_t = within-chunk cumulative log decay):
    (I + L) Delta = beta*V - (beta*gamma*K) S0,   L[t,i] = beta_t exp(c_t-c_i) (k_t.k_i), i < t
    O     = Gamma Q S0 + A Delta,                 A[t,i] = exp(c_t-c_i) (q_t.k_i),        i <= t
    S_end = gamma_C S0 + Khat^T Delta,            Khat_i = exp(c_C-c_i) k_i
(I + L)^-1 is built for every chunk at once by recursive block doubling (stable: it is block forward
substitution), everything that does not depend on the state is precomputed in parallel, and the only
sequential work is one [128+C,128]x[128,128] matmul per chunk and head.
"""
import jax
import jax.numpy as jnp

EPS = 1e-6
F32 = jnp.float32
BF16 = jnp.bfloat16
HIGHEST = jax.lax.Precision.HIGHEST
CHUNK = 64
SMALL = 32  # inner dims below this use broadcast-multiply-reduce (VPU) instead of tiny dot_generals
UNROLL_MAX = 128


def _l2norm(x):
    return x * jax.lax.rsqrt(jnp.sum(x * x, axis=-1, keepdims=True) + EPS)


def _mm(a, b):
    """a [..., i, j] @ b [..., j, k] with identical batch shapes, float32-accurate."""
    if a.shape[-1] < SMALL:
        return jnp.sum(a[..., :, :, None] * b[..., None, :, :], axis=-2)
    batch = a.shape[:-2]
    a2 = a.reshape((-1,) + a.shape[-2:])
    b2 = b.reshape((-1,) + b.shape[-2:])
    r = jax.lax.dot_general(a2, b2, (((2,), (1,)), ((0,), (0,))), precision=HIGHEST)
    return r.reshape(batch + r.shape[-2:])


def _gram(a, b):
    """a [..., i, d] , b [..., j, d] -> [..., i, j] = a @ b^T, float32-accurate."""
    batch = a.shape[:-2]
    a2 = a.reshape((-1,) + a.shape[-2:])
    b2 = b.reshape((-1,) + b.shape[-2:])
    r = jax.lax.dot_general(a2, b2, (((2,), (2,)), ((0,), (0,))), precision=HIGHEST)
    return r.reshape(batch + r.shape[-2:])


def run(q, k, v, beta, g, initial_state):
    B, T, HK, D = q.shape
    HV = v.shape[2]
    R = HV // HK  # value heads per key head (repeat_interleave)
    DV = v.shape[-1]

    C = CHUNK
    while C // 2 >= T and C > 1:
        C //= 2
    Tp = -(-T // C) * C
    nC = Tp // C

    qn = _l2norm(q.astype(F32)) * F32(1.0 / (float(D) ** 0.5))
    kn = _l2norm(k.astype(F32))
    vf = v.astype(F32)
    beta = beta.astype(F32)
    g = g.astype(F32)
    if Tp != T:  # neutral tokens: beta = 0, g = 0, k = q = v = 0 leave the state untouched
        pad = Tp - T
        qn = jnp.pad(qn, ((0, 0), (0, pad), (0, 0), (0, 0)))
        kn = jnp.pad(kn, ((0, 0), (0, pad), (0, 0), (0, 0)))
        vf = jnp.pad(vf, ((0, 0), (0, pad), (0, 0), (0, 0)))
        beta = jnp.pad(beta, ((0, 0), (0, pad), (0, 0)))
        g = jnp.pad(g, ((0, 0), (0, pad), (0, 0)))

    # head-major layouts; value head 3*h + r lives at [h, r]
    qn = jnp.transpose(qn, (0, 2, 1, 3))  # [B,HK,Tp,D]
    kn = jnp.transpose(kn, (0, 2, 1, 3))
    vf = jnp.transpose(vf, (0, 2, 1, 3)).reshape(B, HK, R, nC, C, DV)
    beta = jnp.transpose(beta, (0, 2, 1)).reshape(B, HK, R, nC, C)
    g = jnp.transpose(g, (0, 2, 1)).reshape(B, HK, R, nC, C)
    c = jnp.cumsum(g, axis=-1)  # [B,HK,R,nC,C], <= 0 and non-increasing

    # ---- Gram matrices for every chunk: [Q; K] K^T ----------------------------------------------
    knc = kn.reshape(B, HK, nC, C, D)
    qnc = qn.reshape(B, HK, nC, C, D)
    grams = _gram(jnp.concatenate([qnc, knc], axis=-2), knc)  # [B,HK,nC,2C,C]
    qk = grams[..., :C, :]
    kk = grams[..., C:, :]

    # ---- (I + L)^-1 for all chunks by block doubling --------------------------------------------
    X = jnp.ones((B, HK, R, Tp, 1, 1), F32)
    s = 1
    while s < C:
        nb = Tp // (2 * s)
        nbc = C // (2 * s)  # diagonal 2s-blocks per chunk
        gd = kk.reshape(B, HK, nC, nbc, 2 * s, nbc, 2 * s)
        gd = jnp.transpose(gd, (0, 1, 2, 3, 5, 4, 6)).reshape(B, HK, nC, nbc * nbc, 2 * s, 2 * s)
        gd = gd[:, :, :, ::nbc + 1]  # the nbc diagonal blocks
        gram = gd[..., s:, :s].reshape(B, HK, nb, s, s)  # rows late, cols early
        cp = c.reshape(B, HK, R, nb, 2, s)
        bp = beta.reshape(B, HK, R, nb, 2, s)
        decay = jnp.exp(jnp.minimum(cp[..., 1, :, None] - cp[..., 0, None, :], 0.0))
        blk = (bp[..., 1, :, None] * decay) * gram[:, :, None]  # [B,HK,R,nb,s,s]
        xp = X.reshape(B, HK, R, nb, 2, s, s)
        ai = xp[..., 0, :, :]
        di = xp[..., 1, :, :]
        low = -_mm(di, _mm(blk, ai))
        top = jnp.concatenate([ai, jnp.zeros_like(ai)], axis=-1)
        bot = jnp.concatenate([low, di], axis=-1)
        X = jnp.concatenate([top, bot], axis=-2)  # [B,HK,R,nb,2s,2s]
        s *= 2
    tinv = X.reshape(B, HK, R, nC, C, C)

    # ---- state-independent chunk quantities ------------------------------------------------------
    knc = knc[:, :, None]  # [B,HK,1,nC,C,D]
    qnc = qnc[:, :, None]
    gam = jnp.exp(c)  # [B,HK,R,nC,C]
    rhs = jnp.concatenate([beta[..., None] * vf, (beta * gam)[..., None] * knc], axis=-1)  # [..,C,DV+D]
    sol = _mm(tinv, rhs)  # [D0 | W]

    dc = c[..., :, None] - c[..., None, :]
    tril = jnp.tril(jnp.ones((C, C), jnp.bool_))
    amat = jnp.where(tril, jnp.exp(jnp.minimum(dc, 0.0)), 0.0) * qk[:, :, None]  # [B,HK,R,nC,C,C]
    c_end = c[..., -1:]
    khat_t = jnp.swapaxes(jnp.exp(c_end - c)[..., None] * knc, -1, -2)  # [B,HK,R,nC,D,C]
    y = jnp.concatenate([khat_t, amat], axis=-2)  # [..,D+C,C]
    z = _mm(y, sol)  # [..,D+C,DV+D]
    bias = z[..., :DV]  # [Nb ; O0]
    eye = jnp.eye(D, dtype=F32)
    base = jnp.concatenate(
        [jnp.exp(c_end)[..., None] * eye, gam[..., None] * qnc], axis=-2)  # [..,D+C,D]
    lin = base - z[..., DV:]  # [M ; P]

    # ---- sequential part: one matmul per chunk ---------------------------------------------------
    state = initial_state.astype(F32).reshape(B, HK, R, D, DV)
    if nC <= UNROLL_MAX:
        outs = []
        for j in range(nC):
            r = _mm(lin[:, :, :, j], state) + bias[:, :, :, j]
            state = r[..., :D, :]
            outs.append(r[..., D:, :].astype(BF16))
        out = jnp.stack(outs, axis=3)  # [B,HK,R,nC,C,DV]
    else:
        def step(st, xs):
            lin_j, bias_j = xs
            r = _mm(lin_j, st) + bias_j
            return r[..., :D, :], r[..., D:, :].astype(BF16)

        state, out = jax.lax.scan(step, state, (jnp.moveaxis(lin, 3, 0), jnp.moveaxis(bias, 3, 0)))
        out = jnp.moveaxis(out, 0, 3)

    out = out.reshape(B, HV, Tp, DV)
    out = jnp.transpose(out, (0, 2, 1, 3))[:, :T]
    return out, state.reshape(B, HV, D, DV)

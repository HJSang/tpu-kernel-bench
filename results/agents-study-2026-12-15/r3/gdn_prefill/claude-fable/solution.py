"""Gated DeltaNet prefill: chunked (HF-style) delta rule, all float32, plain JAX/XLA.

Per chunk of C tokens and per value head, with G the in-chunk cumulative log decay:
    L[t,s] = beta_t exp(G_t-G_s) (k_t.k_s)  (s<t),   M[t,s] = exp(G_t-G_s) (q_t.k_s)  (s<=t)
    Tinv = (I+L)^-1 (blocked recursive inverse, log2(C) levels)
    delta = Tinv beta V - (Tinv beta gamma K) S0
    out   = M Tinv beta V + (gamma Q - M Tinv beta gamma K) S0
    S_C   = gamma_C S0 + (exp(G_C-G_s) K)^T delta
Everything that does not involve the state is computed for all chunks at once; the scan over
chunks does two MXU matmuls against the state.
"""
import jax
import jax.numpy as jnp
import numpy as np

EPS = 1e-6
F32 = jnp.float32
BF16 = jnp.bfloat16
HIGHEST = jax.lax.Precision.HIGHEST
CHUNK = 64
SMALL = 8  # block sizes up to this use elementwise products instead of tiny batched matmuls


def _mm(a, b):
    return jnp.matmul(a, b, precision=HIGHEST)


def _bmm(a, b):
    if a.shape[-1] <= SMALL:
        return jnp.sum(a[..., :, :, None] * b[..., None, :, :], axis=-2)
    return _mm(a, b)


def _unit_lower_inverse(low):
    """(I + low)^-1 for strictly lower triangular low [..., C, C], C a power of two."""
    c = low.shape[-1]
    lead = low.shape[:-2]
    inv = jnp.ones(lead + (c, 1, 1), F32)  # inverses of the diagonal blocks, block size m
    m = 1
    while m < c:
        nb = c // (2 * m)
        off = jnp.stack([low[..., b * 2 * m + m:(b + 1) * 2 * m, b * 2 * m:b * 2 * m + m]
                         for b in range(nb)], axis=-3)  # [..., nb, m, m]
        pairs = inv.reshape(lead + (nb, 2, m, m))
        a, d = pairs[..., 0, :, :], pairs[..., 1, :, :]
        if m == 1:
            x = -off
        else:
            x = -_bmm(d, _bmm(off, a))
        top = jnp.concatenate([a, jnp.zeros_like(a)], axis=-1)
        bot = jnp.concatenate([x, d], axis=-1)
        inv = jnp.concatenate([top, bot], axis=-2)  # [..., nb, 2m, 2m]
        m *= 2
    return inv.reshape(lead + (c, c))


def _l2norm(x, scale):
    return x * (jax.lax.rsqrt(jnp.sum(x * x, axis=-1, keepdims=True) + EPS) * F32(scale))


def run(q, k, v, beta, g, initial_state):
    B, T, HK, DK = q.shape
    HV, DV = v.shape[2], v.shape[3]
    R = HV // HK
    C = CHUNK
    if T < C:
        C = 1
        while C < T:
            C *= 2
    n = -(-T // C)
    pad = n * C - T

    qn = _l2norm(q.astype(F32), 1.0 / np.sqrt(float(DK)))
    kn = _l2norm(k.astype(F32), 1.0)
    vf = v.astype(F32)
    beta = beta.astype(F32)
    g = g.astype(F32)
    if pad:
        # padded tokens: zero key/query/value, beta = 0, g = 0 -> state untouched
        qn = jnp.pad(qn, ((0, 0), (0, pad), (0, 0), (0, 0)))
        kn = jnp.pad(kn, ((0, 0), (0, pad), (0, 0), (0, 0)))
        vf = jnp.pad(vf, ((0, 0), (0, pad), (0, 0), (0, 0)))
        beta = jnp.pad(beta, ((0, 0), (0, pad), (0, 0)))
        g = jnp.pad(g, ((0, 0), (0, pad), (0, 0)))

    # chunk-major layouts: [n, B, heads, C, ...]
    def chunked(x):
        x = x.reshape((B, n, C) + x.shape[2:])
        perm = (1, 0, 3, 2) + tuple(range(4, x.ndim))
        return jnp.transpose(x, perm)

    Qc = chunked(qn)                      # [n,B,HK,C,DK]
    Kc = chunked(kn)                      # [n,B,HK,C,DK]
    Vc = chunked(vf)                      # [n,B,HV,C,DV]
    bc = chunked(beta)                    # [n,B,HV,C]
    gc = chunked(g)                       # [n,B,HV,C]

    KcT = jnp.swapaxes(Kc, -1, -2)        # [n,B,HK,DK,C]
    KK = _mm(Kc, KcT)                     # [n,B,HK,C,C]
    QK = _mm(Qc, KcT)                     # [n,B,HK,C,C]

    G = jnp.cumsum(gc, axis=-1)           # [n,B,HV,C]
    gamma = jnp.exp(G)
    tail = jnp.exp(G[..., -1:] - G)       # exp(G_C - G_s)
    gamma_last = gamma[..., -1]           # [n,B,HV]

    tril = np.tril(np.ones((C, C), bool))
    strict = np.tril(np.ones((C, C), bool), -1)
    diff = G[..., :, None] - G[..., None, :]              # G_t - G_s
    D = jnp.where(tril, jnp.exp(jnp.where(tril, diff, 0.0)), 0.0)   # [n,B,HV,C,C]

    def rep(x):  # key-head array [n,B,HK,...] -> broadcastable against [n,B,HK,R,...]
        return x[:, :, :, None]

    def split(x):  # [n,B,HV,...] -> [n,B,HK,R,...]
        return x.reshape((n, B, HK, R) + x.shape[3:])

    D5 = split(D)
    b5 = split(bc)
    g5 = split(gamma)
    low = jnp.where(strict, D5 * rep(KK) * b5[..., :, None], 0.0)    # [n,B,HK,R,C,C]
    M = D5 * rep(QK)                                                 # [n,B,HK,R,C,C]

    Tb = _unit_lower_inverse(low) * b5[..., None, :]                 # Tinv diag(beta)
    MT = _mm(M, Tb)                                                  # M Tinv diag(beta)
    E = jnp.concatenate([Tb, MT], axis=-2)                           # [n,B,HK,R,2C,C]

    UM = _mm(E, split(Vc))                                           # [U'; M U']  [n,B,HK,R,2C,DV]
    Eg = (E * g5[..., None, :]).reshape(n, B, HK, R * 2 * C, C)
    WM = _mm(Eg, Kc).reshape(n, B, HK, R, 2 * C, DK)                 # [W; M W]
    gq = g5[..., :, None] * rep(Qc)                                  # gamma Q  [n,B,HK,R,C,DK]
    A = jnp.concatenate([WM[..., :C, :], WM[..., C:, :] - gq], axis=-2)   # [W; -(gamma Q - M W)]
    KpT = rep(KcT) * split(tail)[..., None, :]                       # [n,B,HK,R,DK,C]

    BH = B * HV
    xs = (A.reshape(n, BH, 2 * C, DK),
          UM.reshape(n, BH, 2 * C, DV),
          KpT.reshape(n, BH, DK, C),
          gamma_last.reshape(n, BH, 1, 1))

    def step(S, x):
        a, um, kpt, gl = x
        r = um - _mm(a, S)                 # [delta; out]  [BH,2C,DV]
        S = gl * S + _mm(kpt, r[:, :C, :])
        return S, r[:, C:, :].astype(BF16)

    S0 = initial_state.astype(F32).reshape(BH, DK, DV)
    S, O = jax.lax.scan(step, S0, xs)

    O = O.reshape(n, B, HV, C, DV)
    O = jnp.transpose(O, (1, 0, 3, 2, 4)).reshape(B, n * C, HV, DV)
    if pad:
        O = O[:, :T]
    return O, S.reshape(B, HV, DK, DV)

"""KDA forward + VJP: segment-major chunked (WY) formulation in plain JAX.

Each (batch, segment) is gathered into its own zero-padded sequence so chunks never
straddle a segment boundary.  Intra-chunk work is batched matmuls; the inter-chunk
recurrence is a linear recurrence S_{c+1} = M_c S_c + B_c (one matmul per chunk).
The backward pass is JAX autodiff of this compact formulation.
"""
import jax
import jax.numpy as jnp

_LOWER_BOUND = -5.0
_CHUNK = 32
_HI = jax.lax.Precision.HIGHEST


def _mm(spec, a, b):
    return jnp.einsum(spec, a, b, precision=_HI, preferred_element_type=jnp.float32)


def _rec_fwd_impl(M, Bc, s0):
    nc = M.shape[-3]
    s = s0
    states = []
    for c in range(nc):
        states.append(s)
        s = _mm("...kl,...lv->...kv", M[..., c, :, :], s) + Bc[..., c, :, :]
    return jnp.stack(states, axis=-3), s


@jax.custom_vjp
def _lin_rec(M, Bc, s0):
    """States at chunk starts and final state of S_{c+1} = M_c S_c + B_c."""
    return _rec_fwd_impl(M, Bc, s0)


def _lin_rec_fwd(M, Bc, s0):
    sst, s = _rec_fwd_impl(M, Bc, s0)
    return (sst, s), (M, sst)


def _lin_rec_bwd(res, cts):
    M, sst = res
    dsst, g = cts
    nc = M.shape[-3]
    gnext = [None] * nc
    for c in range(nc - 1, -1, -1):
        gnext[c] = g  # cotangent of S_{c+1}
        g = _mm("...lk,...lv->...kv", M[..., c, :, :], g) + dsst[..., c, :, :]
    G = jnp.stack(gnext, axis=-3)
    dM = _mm("...kv,...lv->...kl", G, sst)
    return dM, G, g


_lin_rec.defvjp(_lin_rec_fwd, _lin_rec_bwd)


def _chunked(qs, ks, vs, gs, bs, s0, a_log, bias, valid, nc, chunk):
    # qs/ks/gs: (B,N,H,L,K), vs: (B,N,H,L,V), bs: (B,N,H,L), s0: (B,N,H,K,V)
    B, N, H, L, K = qs.shape
    V = vs.shape[-1]
    f32 = jnp.float32
    qn = qs * jax.lax.rsqrt(jnp.sum(qs * qs, -1, keepdims=True) + 1e-6) * (K ** -0.5)
    kn = ks * jax.lax.rsqrt(jnp.sum(ks * ks, -1, keepdims=True) + 1e-6)
    z = jnp.exp(a_log).reshape(1, 1, H, 1, 1) * (gs + bias.reshape(1, 1, H, 1, K))
    v5 = valid[:, :, None, :, None]
    logd = jnp.where(v5, _LOWER_BOUND * jax.nn.sigmoid(z), 0.0)
    kn = jnp.where(v5, kn, 0.0)
    bt = jnp.where(valid[:, :, None, :], bs, 0.0)

    shp = (B, N, H, nc, chunk)
    qn = qn.reshape(*shp, K)
    kn = kn.reshape(*shp, K)
    logd = logd.reshape(*shp, K)
    vc = vs.reshape(*shp, V)
    bt = bt.reshape(*shp)

    g = jnp.cumsum(logd, axis=-2)
    m = chunk // 2 - 1
    gm = g[..., m:m + 1, :]
    gC = g[..., chunk - 1:, :]
    e_pos = jnp.exp(g - gm)
    e_neg = jnp.exp(gm - g)
    kgm = kn * e_pos
    kinvm = kn * e_neg
    qgm = qn * e_pos
    eg = jnp.exp(g)
    Kg = kn * eg
    Qg = qn * eg
    Kc = kn * jnp.exp(gC - g)
    gam = jnp.exp(gC[..., 0, :])  # (..., nc, K)

    row = jnp.arange(chunk)[:, None]
    col = jnp.arange(chunk)[None, :]
    strict = row > col
    incl = row >= col
    araw = _mm("...tk,...jk->...tj", kgm, kinvm)
    praw = _mm("...tk,...jk->...tj", qgm, kinvm)
    nm = jnp.where(strict, araw, 0.0) * bt[..., None, :]
    pm = jnp.where(incl, praw, 0.0) * bt[..., None, :]

    # (I + nm)^-1 = prod_i (I + Y^(2^i)), Y = -nm nilpotent.
    eye = jnp.eye(chunk, dtype=f32)
    y = -nm
    tinv = eye + y
    p = y
    steps = 1
    while (1 << steps) < chunk:
        p = _mm("...ij,...jk->...ik", p, p)
        tinv = tinv + _mm("...ij,...jk->...ik", tinv, p)
        steps += 1

    U = _mm("...ij,...jv->...iv", tinv, vc)
    W = _mm("...ij,...jk->...ik", tinv, Kg)
    kcb = Kc * bt[..., None]
    M = gam[..., :, None] * jnp.eye(K, dtype=f32) - _mm("...tk,...tl->...kl", kcb, W)
    Bc = _mm("...tk,...tv->...kv", kcb, U)

    sst, s = _lin_rec(M, Bc, s0)  # sst: (B,N,H,nc,K,V)
    R = U - _mm("...tk,...kv->...tv", W, sst)
    O = _mm("...tk,...kv->...tv", Qg, sst) + _mm("...tj,...jv->...tv", pm, R)
    return O.reshape(B, N, H, L, V), s


def run(query, key, value, gate, beta, initial_state, a_log, delta_time_bias,
        segment_ids, dout, dfinal_state):
    H, B, T, K = query.shape
    V = value.shape[-1]
    N = initial_state.shape[1]
    chunk = _CHUNK
    nc = -(-T // chunk)
    L = nc * chunk
    f32 = jnp.float32

    ids = segment_ids.astype(jnp.int32)
    member = ids[:, None, :] == jnp.arange(1, N + 1, dtype=jnp.int32)[None, :, None]  # (B,N,T)
    lens = jnp.sum(member, axis=-1)
    starts = jnp.argmax(member, axis=-1).astype(jnp.int32)
    jj = jnp.arange(L, dtype=jnp.int32)
    valid = jj[None, None, :] < lens[..., None]  # (B,N,L)
    gidx = jnp.clip(starts[..., None] + jj, 0, T - 1)  # (B,N,L)

    def to_seq(x):  # (H,B,T,D) -> (B,N,H,L,D)
        xt = jnp.transpose(x, (1, 0, 2, 3)).astype(f32)[:, None]
        return jnp.take_along_axis(xt, gidx[:, :, None, :, None], axis=3)

    def to_seq3(x):  # (H,B,T) -> (B,N,H,L)
        xt = jnp.transpose(x, (1, 0, 2)).astype(f32)[:, None]
        return jnp.take_along_axis(xt, gidx[:, :, None, :], axis=3)

    qs, ks, vs, gs = to_seq(query), to_seq(key), to_seq(value), to_seq(gate)
    bs = to_seq3(beta)
    dos = jnp.where(valid[:, :, None, :, None], to_seq(dout), 0.0)

    def f(qs, ks, vs, gs, bs, s0, al, bias):
        return _chunked(qs, ks, vs, gs, bs, s0, al, bias, valid, nc, chunk)

    (o_seq, final), vjp = jax.vjp(f, qs, ks, vs, gs, bs, initial_state.astype(f32),
                                   a_log.astype(f32), delta_time_bias.astype(f32))
    dqs, dks, dvs, dgs, dbs, ds0, dal, dbias = vjp((dos, dfinal_state.astype(f32)))

    # Map segment-major sequences back to token order.
    n_of_t = jnp.clip(ids - 1, 0, N - 1)  # (B,T)
    st_of_t = jnp.take_along_axis(starts, n_of_t, axis=1)
    pos = jnp.clip(jnp.arange(T, dtype=jnp.int32)[None, :] - st_of_t, 0, L - 1)
    flat = n_of_t * L + pos  # (B,T)
    tmask = ids > 0

    def from_seq(x, dtype):  # (B,N,H,L,D) -> (H,B,T,D)
        D = x.shape[-1]
        xt = jnp.transpose(x, (0, 2, 1, 3, 4)).reshape(B, H, N * L, D)
        y = jnp.take_along_axis(xt, flat[:, None, :, None], axis=2)  # (B,H,T,D)
        y = jnp.where(tmask[:, None, :, None], y, 0.0)
        return jnp.transpose(y, (1, 0, 2, 3)).astype(dtype)

    def from_seq3(x, dtype):  # (B,N,H,L) -> (H,B,T)
        xt = jnp.transpose(x, (0, 2, 1, 3)).reshape(B, H, N * L)
        y = jnp.take_along_axis(xt, flat[:, None, :], axis=2)
        y = jnp.where(tmask[:, None, :], y, 0.0)
        return jnp.transpose(y, (1, 0, 2)).astype(dtype)

    out = from_seq(o_seq, query.dtype)
    return (out, final,
            from_seq(dqs, query.dtype), from_seq(dks, key.dtype), from_seq(dvs, value.dtype),
            from_seq(dgs, gate.dtype), from_seq3(dbs, beta.dtype),
            ds0, dal, dbias)

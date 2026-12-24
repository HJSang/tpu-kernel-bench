"""Chunked (WY / delta-rule) KDA forward with autodiff VJP, segment-aware.

Per chunk of C tokens, intra-chunk interactions use the exact per-channel decay
exp(G_i - G_j) (no factorization, so no overflow), with a hand-written VJP for
that decay-masked product. Variable-length segments are handled generally: each
token decays/updates only its own state slot; intra-chunk pairs are masked to
the same segment, and state reads/writes are selected per slot.
"""
import functools

import jax
import numpy as np
import jax.numpy as jnp

_LOWER_BOUND = -5.0
_HI = jax.lax.Precision.HIGHEST


def _ein(spec, *xs):
    return jnp.einsum(spec, *xs, precision=_HI, preferred_element_type=jnp.float32)


def _decay_mat(G, M):
    """E[..., i, j, c] = M_ij * exp(G_ic - G_jc)."""
    diff = G[..., :, None, :] - G[..., None, :, :]
    Mb = M[..., None]
    return jnp.where(Mb, jnp.exp(jnp.where(Mb, diff, 0.0)), 0.0)


@jax.custom_vjp
def _tri_prod(a, b, G, M):
    """A[..., i, j] = sum_c a_ic b_jc M_ij exp(G_ic - G_jc)."""
    E = _decay_mat(G, M)
    return jnp.sum(a[..., :, None, :] * b[..., None, :, :] * E, axis=-1)


def _tri_fwd(a, b, G, M):
    return _tri_prod(a, b, G, M), (a, b, G, M)


def _tri_bwd(res, dA):
    a, b, G, M = res
    E = _decay_mat(G, M)
    da = jnp.sum(dA[..., None] * b[..., None, :, :] * E, axis=-2)
    db = jnp.sum(dA[..., None] * a[..., :, None, :] * E, axis=-3)
    dG = _reduce_to(a * da, G.shape) - _reduce_to(b * db, G.shape)
    return _reduce_to(da, a.shape), _reduce_to(db, b.shape), dG, None


def _reduce_to(x, shape):
    axes = tuple(i for i, (s, t) in enumerate(zip(shape, x.shape)) if s == 1 and t != 1)
    return jnp.sum(x, axis=axes, keepdims=True) if axes else x


_tri_prod.defvjp(_tri_fwd, _tri_bwd)


def _unit_lower_inverse(A, C):
    """(I + A)^-1 for strictly lower-triangular A, by recursive 2x2 block inversion.

    P holds the inverse of the block-diagonal part with blocks of size s; doubling
    s fills the lower-left block of each 2s block with -D^-1 L21 A^-1 = -(P L21 P).
    Only batched matmuls, no sequential substitution loop.
    """
    idx = np.arange(C)
    P = None
    s = 1
    while s < C:
        msk = (((idx[:, None] // s) % 2 == 1) & ((idx[None, :] // s) % 2 == 0)
               & (idx[:, None] // (2 * s) == idx[None, :] // (2 * s)))
        Loff = jnp.where(jnp.asarray(msk), A, 0.0)
        if P is None:
            P = jnp.eye(C, dtype=jnp.float32) - Loff
        else:
            P = P - _ein("...ij,...jk->...ik", _ein("...ij,...jk->...ik", P, Loff), P)
        s *= 2
    if P is None:
        P = jnp.broadcast_to(jnp.eye(C, dtype=jnp.float32), A.shape)
    return P


def _forward(query, key, value, gate, beta, initial_state, a_log, bias, seg, chunk):
    H, B, T, K = query.shape
    V = value.shape[-1]
    N = initial_state.shape[1]
    C = chunk
    Tp = ((T + C - 1) // C) * C
    pad = Tp - T

    q = query.astype(jnp.float32)
    k = key.astype(jnp.float32)
    v = value.astype(jnp.float32)
    g = gate.astype(jnp.float32)
    bt = beta.astype(jnp.float32)
    q = q * jax.lax.rsqrt(jnp.sum(q * q, -1, keepdims=True) + 1e-6) * (K ** -0.5)
    k = k * jax.lax.rsqrt(jnp.sum(k * k, -1, keepdims=True) + 1e-6)
    z = jnp.exp(a_log.astype(jnp.float32)).reshape(H, 1, 1, 1) * (g + bias.reshape(H, 1, 1, K))
    ld = _LOWER_BOUND * jax.nn.sigmoid(z)

    if pad:
        p4 = ((0, 0), (0, 0), (0, pad), (0, 0))
        q, k, v, ld = (jnp.pad(x, p4) for x in (q, k, v, ld))
        bt = jnp.pad(bt, ((0, 0), (0, 0), (0, pad)))
        seg = jnp.pad(seg, ((0, 0), (0, pad)))
    nc = Tp // C
    q = q.reshape(H, B, nc, C, K)
    k = k.reshape(H, B, nc, C, K)
    v = v.reshape(H, B, nc, C, V)
    ld = ld.reshape(H, B, nc, C, K)
    bt = bt.reshape(H, B, nc, C)
    seg = seg.reshape(B, nc, C)

    slots = jnp.arange(1, N + 1, dtype=seg.dtype).reshape(N, 1, 1, 1)
    m = (seg[None] == slots)                          # (N, B, nc, C)
    mf = m.astype(jnp.float32)
    valid = seg > 0                                   # (B, nc, C)
    bt = bt * valid.astype(jnp.float32)[None]

    # Per-slot inclusive cumulative log decay inside each chunk.
    ldn = ld[None] * mf[:, None, :, :, :, None]       # (N, H, B, nc, C, K)
    Gn = jnp.cumsum(ldn, axis=-2)
    Gtok = jnp.sum(Gn * mf[:, None, :, :, :, None], axis=0)   # (H, B, nc, C, K)
    Gend = Gn[..., -1, :]                             # (N, H, B, nc, K)

    ii = jnp.arange(C)
    same = (seg[..., :, None] == seg[..., None, :]) & valid[..., :, None]   # (B, nc, C, C)
    M_incl = same & (ii[None, :] <= ii[:, None])
    M_strict = same & (ii[None, :] < ii[:, None])
    M_incl = jnp.broadcast_to(M_incl[None], (H, B, nc, C, C))

    ab = jnp.stack([q, k])                            # (2, H, B, nc, C, K)
    A = _tri_prod(ab, k[None], Gtok[None], M_incl[None]) * bt[None, ..., None, :]
    Aqk = A[0]
    Akk = jnp.where(M_strict[None], A[1], 0.0)

    eG = jnp.exp(Gtok)
    kg = k * eG
    qg = q * eG
    Tinv = _unit_lower_inverse(Akk, C)
    u = _ein("hbnij,hbnjv->hbniv", Tinv, v)
    w = _ein("hbnij,hbnjk->hbnik", Tinv, kg)

    # Key weights for the end-of-chunk state update of each slot.
    ex = jnp.where(m[:, None, ..., None], Gend[..., None, :] - Gtok[None], 0.0)
    kw = k[None] * jnp.exp(ex) * (mf[:, None, ..., None] * bt[None, ..., None])  # (N,H,B,nc,C,K)
    dend = jnp.exp(Gend)                              # (N, H, B, nc, K)

    S = jnp.transpose(initial_state.astype(jnp.float32), (1, 2, 0, 3, 4))  # (N, H, B, K, V)
    outs = []
    for c in range(nc):
        mc = mf[:, None, :, c, :, None]               # (N, 1, B, C, 1)
        wS = _ein("hbik,nhbkv->nhbiv", w[:, :, c], S)
        r = u[:, :, c] - jnp.sum(mc * wS, axis=0)
        qS = _ein("hbik,nhbkv->nhbiv", qg[:, :, c], S)
        o = jnp.sum(mc * qS, axis=0) + _ein("hbij,hbjv->hbiv", Aqk[:, :, c], r)
        outs.append(o)
        S = dend[:, :, :, c, :, None] * S + _ein("nhbjk,hbjv->nhbkv", kw[:, :, :, c], r)
    out = jnp.stack(outs, axis=2).reshape(H, B, Tp, V)[:, :, :T]
    final = jnp.transpose(S, (2, 0, 1, 3, 4))
    return out, final


def run(query, key, value, gate, beta, initial_state, a_log, delta_time_bias,
        segment_ids, dout, dfinal_state):
    T = query.shape[2]
    chunk = 64 if T >= 64 else max(8, ((T + 7) // 8) * 8)
    fwd = functools.partial(_forward, seg=segment_ids.astype(jnp.int32), chunk=chunk)
    (out, final), vjp = jax.vjp(fwd, query, key, value, gate, beta, initial_state,
                                a_log, delta_time_bias)
    grads = vjp((dout.astype(jnp.float32), dfinal_state.astype(jnp.float32)))
    mask = (segment_ids > 0)
    dq, dk, dv, dg, db, ds, da, dbias = grads
    m4 = mask[None, :, :, None]
    return (out.astype(query.dtype), final,
            jnp.where(m4, dq, 0).astype(query.dtype),
            jnp.where(m4, dk, 0).astype(key.dtype),
            jnp.where(m4, dv, 0).astype(value.dtype),
            jnp.where(m4, dg, 0).astype(gate.dtype),
            jnp.where(mask[None], db, 0).astype(beta.dtype),
            ds.astype(jnp.float32), da.astype(jnp.float32), dbias.astype(jnp.float32))

"""KDA forward + VJP: loop-free chunked formulation in XLA.

Every (batch, segment, head) is an independent lane over the whole time axis
(tokens of other segments / padding are identity steps: decay 1, beta 0, k 0,
q 0).  Time is cut into chunks of 16 tokens.  Inside a chunk the recurrence
is solved in closed form with small MXU matmuls (the per-channel cumulative
decay is factored around the chunk midpoint, so |exponent| <= 40 and float32
never overflows), which gives one affine map per chunk
    S_next = Phi @ S + Psi,   out = OK @ S + OV
computed for all chunks in parallel.  Only the 64x64 state chain over chunks
is sequential (unrolled, no while loop).  The VJP is reverse-mode autodiff of
this loop-free graph.
"""
import jax
import jax.numpy as jnp
from jax import lax

_LOWER_BOUND = -5.0
_C = 16  # chunk length; 5 * _C / 2 = 40 keeps exp() factors inside float32


def _mm(a, b):
    # Platform-default matmul precision (same as the baselines' einsums).  Checked on CPU with both
    # operands of every matmul rounded to bfloat16: worst error stays below 0.2x of the tolerance.
    return jnp.matmul(a, b)


def _t(x):
    return jnp.swapaxes(x, -1, -2)


@jax.custom_vjp
def _chain(phi, psi, s0):
    """s_{i+1} = phi_i @ s_i + psi_i over the chunk axis (3); returns (all chunk-start states, final)."""
    s = s0
    starts = []
    for i in range(phi.shape[3]):
        starts.append(s)
        s = _mm(phi[:, :, :, i], s) + psi[:, :, :, i]
    return jnp.stack(starts, axis=3), s


def _chain_fwd(phi, psi, s0):
    s_all, s = _chain(phi, psi, s0)
    return (s_all, s), (phi, s_all)


def _chain_bwd(residuals, cotangents):
    phi, s_all = residuals
    ds_all, lam = cotangents
    nc = phi.shape[3]
    lams = [None] * nc
    for i in reversed(range(nc)):
        lams[i] = lam
        lam = _mm(_t(phi[:, :, :, i]), lam) + ds_all[:, :, :, i]
    dpsi = jnp.stack(lams, axis=3)
    return _mm(dpsi, _t(s_all)), dpsi, lam


_chain.defvjp(_chain_fwd, _chain_bwd)


@jax.custom_vjp
def _unit_inv(n):
    """(I - n)^-1 for strictly lower-triangular n: (I + n)(I + n^2)(I + n^4)... (n is nilpotent)."""
    size = n.shape[-1]
    x = jnp.eye(size, dtype=n.dtype) + n
    npow = n
    span = 2
    while span < size:
        npow = _mm(npow, npow)
        x = x + _mm(x, npow)
        span *= 2
    return x


def _unit_inv_fwd(n):
    x = _unit_inv(n)
    return x, x


def _unit_inv_bwd(x, dx):
    xt = _t(x)
    return (_mm(_mm(xt, dx), xt),)


_unit_inv.defvjp(_unit_inv_fwd, _unit_inv_bwd)


def _forward(query, key, value, gate, beta, initial_state, a_log, delta_time_bias, segment_ids):
    heads, batch, time, key_dim = query.shape
    value_dim = value.shape[-1]
    segments = initial_state.shape[1]
    f32 = jnp.float32
    C = _C
    pad = (-time) % C
    tp = time + pad
    nc = tp // C

    q = query.astype(f32)
    k = key.astype(f32)
    q = q * (lax.rsqrt(jnp.sum(q * q, axis=-1, keepdims=True) + 1e-6) * (key_dim ** -0.5))
    k = k * lax.rsqrt(jnp.sum(k * k, axis=-1, keepdims=True) + 1e-6)
    z = jnp.exp(a_log.astype(f32)).reshape(heads, 1, 1, 1) * (
        gate.astype(f32) + delta_time_bias.astype(f32).reshape(heads, 1, 1, key_dim))
    w = _LOWER_BOUND * jax.nn.sigmoid(z)
    v = value.astype(f32)
    bt = beta.astype(f32)

    seg = segment_ids
    if pad:
        p4 = ((0, 0), (0, 0), (0, pad), (0, 0))
        q, k, w, v = (jnp.pad(x, p4) for x in (q, k, w, v))
        bt = jnp.pad(bt, ((0, 0), (0, 0), (0, pad)))
        seg = jnp.pad(seg, ((0, 0), (0, pad)))

    # lane mask [B, N, 1, T, 1]
    m = (seg[:, None, :] == jnp.arange(1, segments + 1, dtype=seg.dtype)[None, :, None]).astype(f32)
    m = m[:, :, None, :, None]

    def lanes(x):  # [H, B, T, D] -> [B, 1, H, T, D]
        return jnp.transpose(x, (1, 0, 2, 3))[:, None]

    def chunks(x):  # [B, N, H, T, D] -> [B, N, H, nc, C, D]
        return x.reshape(x.shape[:3] + (nc, C, x.shape[-1]))

    kl = chunks(lanes(k) * m)
    ql = chunks(lanes(q) * m)
    wl = chunks(lanes(w) * m)
    bl = chunks(lanes(bt[..., None]) * m)
    vl = chunks(jnp.broadcast_to(lanes(v), (batch, segments, heads, tp, value_dim)))

    g = jnp.cumsum(wl, axis=-2)                      # inclusive cumulative log decay
    g_ref = g[..., C // 2 - 1:C // 2, :]
    g_last = g[..., C - 1:C, :]
    a = jnp.exp(g - g_ref)
    b_inv = jnp.exp(g_ref - g)
    eg = jnp.exp(g)
    kb = kl * bl
    e = kb * jnp.exp(g_last - g)                     # [.., C, K]
    k_til = kl * eg
    q_til = ql * eg

    left = jnp.concatenate([kl * a, ql * a], axis=-2)        # [.., 2C, K]
    right = jnp.swapaxes(kb * b_inv, -1, -2)                  # [.., K, C]
    prod = _mm(left, right)                                   # [.., 2C, C]
    tri = jnp.tril(jnp.ones((C, C), f32))
    eye = jnp.eye(C, dtype=f32)
    n1 = prod[..., :C, :] * (eye - tri)                       # -M (strictly lower)
    qm = prod[..., C:, :] * tri

    x = _unit_inv(n1)                                         # (I + M)^-1

    wmat = _mm(jnp.concatenate([_t(e), qm], axis=-2), x)   # [.., K+C, C]
    res = _mm(wmat, jnp.concatenate([k_til, vl], axis=-1))                    # [.., K+C, K+V]
    phi = jnp.exp(jnp.swapaxes(g_last, -1, -2)) * jnp.eye(key_dim, dtype=f32) - res[..., :key_dim, :key_dim]
    psi = res[..., :key_dim, key_dim:]
    ok = q_til - res[..., key_dim:, :key_dim]
    ov = res[..., key_dim:, key_dim:]

    s_all, s = _chain(phi, psi, initial_state.astype(f32))   # [B, N, H, nc, K, V]
    out = _mm(ok, s_all) + ov                                 # [B, N, H, nc, C, V]
    out = jnp.sum(out.reshape(batch, segments, heads, tp, value_dim), axis=1)
    out = jnp.transpose(out, (1, 0, 2, 3))[:, :, :time]
    return out.astype(query.dtype), s


def run(query, key, value, gate, beta, initial_state, a_log, delta_time_bias,
        segment_ids, dout, dfinal_state):
    def objective(q, k, v, g, b, state, a, bias):
        out, final = _forward(q, k, v, g, b, state, a, bias, segment_ids)
        loss = jnp.sum(out.astype(jnp.float32) * dout.astype(jnp.float32))
        loss += jnp.sum(final * dfinal_state)
        return loss, (out, final)

    (_, (out, final)), grads = jax.value_and_grad(objective, argnums=tuple(range(8)), has_aux=True)(
        query, key, value, gate, beta, initial_state, a_log, delta_time_bias
    )
    token_mask = segment_ids > 0
    grads = (
        *(g * token_mask[None, :, :, None] for g in grads[:4]),
        grads[4] * token_mask[None, :, :],
        *grads[5:],
    )
    return (out, final, *grads)

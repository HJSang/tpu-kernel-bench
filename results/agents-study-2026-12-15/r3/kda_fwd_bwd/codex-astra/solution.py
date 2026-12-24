"""Segmented KDA and its adjoint, with a value-tiled on-chip state tape."""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _shift(x, n):
    return pltpu.roll(x, n % 8, axis=0) if n else x


def _sum8(xs):
    a, b, c, d, e, f, g, h = xs
    return ((a + b) + (c + d)) + ((e + f) + (g + h))


def _project(key, states, k_groups):
    # Diagonal d stores the state for value row (i - d) at key row i.
    # Restore the value row before adding up the eight key rows.
    p = _sum8([_shift(key * s, -d) for d, s in enumerate(states)])
    # Each group of lanes has a different part of K. Butterfly reduction
    # leaves the dot product replicated at all the corresponding lanes.
    step = 64
    while step >= 128 // k_groups:
        p = p + pltpu.roll(p, step, axis=1)
        step //= 2
    return p


def _kernel(ids, q, k, decay, beta, v, do, initial, dfinal,
            out, final, dq, dk, dv, dlog, db, dinitial,
            state, tape, residual, *, k_groups):
    batch = pl.program_id(0)
    time = q.shape[0]
    # Slot zero isolates padding. Both q and do vanish there.
    state[0] = jnp.zeros((8, 8, 128), jnp.float32)
    state[1:] = initial[...]

    def forward(t, _):
        slot = ids[batch, t]
        kt, gt = k[t], decay[t]
        a = [state[slot, d] * gt for d in range(8)]
        for d in range(8):
            tape[t, d] = a[d]
        r = v[t] - _project(kt, a, k_groups)
        residual[t] = r
        u = beta[t] * r
        h = [a[d] + kt * _shift(u, d) for d in range(8)]
        for d in range(8):
            state[slot, d] = h[d]
        out[t] = _project(q[t], h, k_groups)

    jax.lax.fori_loop(0, time, forward, None)
    final[...] = state[1:]
    state[0] = jnp.zeros((8, 8, 128), jnp.float32)
    state[1:] = dfinal[...]

    def reverse(i, _):
        t = time - 1 - i
        slot = ids[batch, t]
        qt, kt, bt = q[t], k[t], beta[t]
        dy = do[t]
        dys = [_shift(dy, d) for d in range(8)]
        dh = [state[slot, d] + qt * dys[d] for d in range(8)]
        du = _project(kt, dh, k_groups)
        r = residual[t]
        dr = bt * du
        dv[t] = dr
        db[t] = du * r
        u = bt * r
        gt = decay[t]
        q_terms, k_terms, g_terms = [], [], []
        for d in range(8):
            a = tape[t, d]
            ud, drd = _shift(u, d), _shift(dr, d)
            da = dh[d] - kt * drd
            state[slot, d] = gt * da
            q_terms.append(dys[d] * (a + kt * ud))
            k_terms.append(dh[d] * ud - a * drd)
            g_terms.append(da * a)
        dq[t] = _sum8(q_terms)
        dk[t] = _sum8(k_terms)
        dlog[t] = _sum8(g_terms)

    jax.lax.fori_loop(0, time, reverse, None)
    dinitial[...] = state[1:]


def _scan(ids, q, k, decay, beta, v, do, initial, dfinal, k_groups):
    b, tiles, time, _, _ = v.shape
    segs = initial.shape[2]
    common = pl.BlockSpec((None, time, 8, 128), lambda i, j, ids: (i, 0, 0, 0))
    token = pl.BlockSpec((None, None, time, 8, 128),
                         lambda i, j, ids: (i, j, 0, 0, 0))
    slot = pl.BlockSpec((None, None, segs, 8, 8, 128),
                        lambda i, j, ids: (i, j, 0, 0, 0, 0))
    ts = jax.ShapeDtypeStruct(v.shape, jnp.float32)
    ss = jax.ShapeDtypeStruct(initial.shape, jnp.float32)
    grid = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1,
        grid=(b, tiles),
        in_specs=(common, common, common, common, token, token, slot, slot),
        out_specs=(token, slot, token, token, token, token, token, slot),
        scratch_shapes=(
            pltpu.VMEM((segs + 1, 8, 8, 128), jnp.float32),
            pltpu.VMEM((time, 8, 8, 128), jnp.float32),
            pltpu.VMEM((time, 8, 128), jnp.float32),
        ),
    )
    # At T=256, double-buffered token and state blocks take 25 MiB.
    # The decayed states, residuals and live state slots take another 9.1 MiB.
    params = pltpu.CompilerParams(vmem_limit_bytes=48 * 1024 * 1024)
    kwargs = {} if jax.default_backend() == "tpu" else dict(interpret=pltpu.InterpretParams())
    return pl.pallas_call(
        functools.partial(_kernel, k_groups=k_groups),
        out_shape=(ts, ss, ts, ts, ts, ts, ts, ss), grid_spec=grid,
        compiler_params=params, **kwargs
    )(ids, q, k, decay, beta, v, do, initial, dfinal)


def _normalize(x):
    x = x.astype(jnp.float32)
    inv = jax.lax.rsqrt(jnp.sum(x * x, axis=-1, keepdims=True) + 1e-6)
    return x * inv, inv


def _norm_grad(x, inv, dx):
    return (dx - x * jnp.sum(x * dx, axis=-1, keepdims=True)) * inv


def run(query, key, value, gate, beta, initial_state, a_log, delta_time_bias,
        segment_ids, dout, dfinal_state):
    h, b, t, dim = query.shape
    vdim = value.shape[-1]
    s = initial_state.shape[1]
    # One 8 x 128 vector per token. Lanes split into (key group, head,
    # value group). Each program scans all heads for one batch and V tile.
    kg = dim // 8
    vg = 128 // (kg * h)
    width = 8 * vg
    tiles = (vdim + width - 1) // width
    pad = tiles * width - vdim

    def pack_k(x):
        x = x.reshape(h, b, t, 8, kg).transpose(1, 2, 3, 4, 0)
        return jnp.broadcast_to(x[..., None], (b, t, 8, kg, h, vg)).reshape(b, t, 8, 128)

    def pack_v(x):
        x = jnp.pad(x, ((0, 0), (0, 0), (0, 0), (0, pad)))
        x = x.reshape(h, b, t, tiles, 8, vg).transpose(1, 3, 2, 4, 0, 5)
        return jnp.broadcast_to(x[..., None, :, :], (b, tiles, t, 8, kg, h, vg)
                                ).reshape(b, tiles, t, 8, 128).astype(jnp.float32)

    # (key row, value row) <-> (key row, diagonal) is an involution.
    rows = jnp.arange(8)
    perm = (8 * rows[:, None] + (rows[:, None] - rows[None, :]) % 8).reshape(64)

    def pack_state(x):
        x = jnp.pad(x, ((0, 0), (0, 0), (0, 0), (0, 0), (0, pad)))
        x = x.reshape(b, s, h, 8, kg, tiles, 8, vg)
        x = x.transpose(3, 6, 0, 5, 1, 4, 2, 7).reshape(64, b, tiles, s, 128)
        return x[perm].reshape(8, 8, b, tiles, s, 128).transpose(2, 3, 4, 1, 0, 5)

    def unpack_state(x):
        x = x.transpose(4, 3, 0, 1, 2, 5).reshape(64, b, tiles, s, 128)
        x = x[perm].reshape(8, 8, b, tiles, s, kg, h, vg)
        return x.transpose(2, 4, 6, 0, 5, 3, 1, 7).reshape(b, s, h, dim, -1)[..., :vdim]

    def unpack_v(x):
        x = x.reshape(b, tiles, t, 8, kg, h, vg)[:, :, :, :, 0]
        return x.transpose(4, 0, 2, 1, 3, 5).reshape(h, b, t, -1)[..., :vdim]

    def reduce_k(x):
        # Sum entire vector tiles before reducing the adjacent value lanes.
        x = jnp.sum(x, axis=1)
        x = jnp.sum(x.reshape(b, t, 8, kg, h, vg), axis=-1)
        return x.transpose(4, 0, 1, 2, 3).reshape(h, b, t, dim)

    valid = (segment_ids > 0)[None, :, :, None]
    q, qinv = _normalize(query)
    k, kinv = _normalize(key)
    scale = dim ** -0.5
    rate = jnp.exp(a_log).reshape(h, 1, 1, 1)
    z = rate * (gate.astype(jnp.float32) + delta_time_bias.reshape(h, 1, 1, dim))
    sig = jax.nn.sigmoid(z)
    decay = jnp.exp(-5.0 * sig)
    bt = jnp.broadcast_to(beta.transpose(1, 2, 0)[:, :, None, None, :, None],
                          (b, t, 8, kg, h, vg)).reshape(b, t, 8, 128)
    y, final, dq, dk, dv, dlog, db, di = _scan(
        segment_ids, pack_k(jnp.where(valid, q * scale, 0)), pack_k(k),
        pack_k(decay), bt.astype(jnp.float32), pack_v(value),
        pack_v(jnp.where(valid, dout, 0)), pack_state(initial_state),
        pack_state(dfinal_state), kg)
    dq = _norm_grad(q, qinv, reduce_k(dq) * scale)
    dk = _norm_grad(k, kinv, reduce_k(dk))
    dz = -5.0 * sig * (1.0 - sig) * reduce_k(dlog)
    dg = rate * dz
    da = jnp.sum(z * dz, axis=(1, 2, 3))
    dbias = jnp.sum(dg, axis=(1, 2)).reshape(-1)
    db = jnp.sum(unpack_v(db), axis=-1)
    bf = query.dtype
    return (unpack_v(y).astype(bf), unpack_state(final), dq.astype(bf), dk.astype(bf),
            unpack_v(dv).astype(bf), dg.astype(bf), db.astype(bf), unpack_state(di),
            da, dbias)

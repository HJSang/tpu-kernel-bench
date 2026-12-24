"""KDA with a vectorized FP32 recurrence and an explicit reverse sweep."""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


_F = jnp.float32
_LANES = 128
_BLOCK = 16


def _forward(ids, q, k, decay, rate, v, init, final, out, saved, residual):
    block = pl.program_id(1)
    start = block * _BLOCK

    @pl.when(block == 0)
    def init_slots():
        final[...] = init[...]

    def step(i, _):
        slot = ids[pl.program_id(0), start + i]
        ki = k[i]
        qi = q[i]
        di = decay[i]
        b = rate[i]
        for p in range(v.shape[1]):
            a = final[slot, p] * di
            r = v[i, p] - jnp.sum(ki * a, axis=0, keepdims=True)
            s = a + ki * (b * r)
            final[slot, p] = s
            out[i, p] = jnp.sum(qi * s, axis=0, keepdims=True)
            # Saving the decayed state makes the log-decay VJP a product,
            # even for very small decays. Rebuild s in the reverse sweep.
            saved[i, p] = a
            residual[i, p] = r

    jax.lax.fori_loop(0, _BLOCK, step, None)


def _backward(ids, q, k, decay, rate, dout, dfinal, saved, residual,
              dinit, dq, dk, dlog, dv, db):
    block = pl.program_id(1)
    start = ids.shape[1] - (block + 1) * _BLOCK

    @pl.when(block == 0)
    def init_slots():
        dinit[...] = dfinal[...]

    def step(j, _):
        i = _BLOCK - 1 - j
        slot = ids[pl.program_id(0), start + i]
        ki = k[i]
        qi = q[i]
        di = decay[i]
        b = rate[i]
        gq = gk = gd = jnp.zeros_like(ki)
        for p in range(dout.shape[1]):
            do = dout[i, p]
            a = saved[i, p]
            r = residual[i, p]
            ds = dinit[slot, p] + qi * do
            du = jnp.sum(ki * ds, axis=0, keepdims=True)
            dr = b * du
            da = ds - ki * dr
            dinit[slot, p] = di * da
            dv[i, p] = dr
            db[i, p] = du * r

            u = b * r
            # Sum across tiles here. The remaining within-head reduction
            # across lanes runs outside the sequential loop.
            gq = gq + (a + ki * u) * do
            gk = gk + (ds * u - a * dr)
            gd = gd + a * da
        dq[i] = gq
        dk[i] = gk
        dlog[i] = gd

    jax.lax.fori_loop(0, _BLOCK, step, None)


def _sweep(kernel, ids, inputs, shapes, reverse):
    # Input 5 and output 0 are the state banks. Consecutive steps in the
    # last grid dimension reuse the same output block in VMEM. All other
    # arrays stream in time order (reverse time order for the VJP).
    batch, time = ids.shape
    blocks = time // _BLOCK

    def spec(shape, state):
        def indices(b, t, slots):
            if state:
                return (b,) + (0,) * (len(shape) - 1)
            return (b, blocks - 1 - t if reverse else t) + (0,) * (len(shape) - 2)

        dims = shape[1:] if state else (_BLOCK, *shape[2:])
        return pl.BlockSpec((None, *dims), indices)

    return pl.pallas_call(
        kernel,
        out_shape=tuple(jax.ShapeDtypeStruct(s, _F) for s in shapes),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(batch, blocks),
            in_specs=tuple(spec(x.shape, i == 5) for i, x in enumerate(inputs)),
            out_specs=tuple(spec(s, i == 0) for i, s in enumerate(shapes)),
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "arbitrary")
        ),
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else False,
    )(ids, *inputs)


def run(query, key, value, gate, beta, initial_state, a_log, delta_time_bias,
        segment_ids, dout, dfinal_state):
    heads, batch, time, keys = query.shape
    values = value.shape[-1]
    width = _LANES // heads
    parts = pl.cdiv(values, width)
    padded = width * parts
    slots = initial_state.shape[1]
    scale = keys ** -0.5
    mask = segment_ids[None, :, :, None] != 0

    def normalize(x):
        x = x.astype(_F)
        scale = jax.lax.rsqrt(jnp.sum(x * x, axis=-1, keepdims=True) + 1.e-6)
        return jnp.where(mask, x * scale, 0.), scale

    q, qinv = normalize(query)
    k, kinv = normalize(key)
    g = gate.astype(_F) + delta_time_bias.reshape(heads, 1, 1, keys)
    gain = jnp.exp(a_log)[:, None, None, None]
    sig = jax.nn.sigmoid(g * gain)
    decay = jnp.where(mask, jnp.exp(-5. * sig), 1.)

    # A state tile holds 'width' value channels for every head. Each
    # column is independent throughout the two recurrences.
    def columns(x):
        x = x.transpose(1, 2, 3, 0)[..., None]
        return jnp.broadcast_to(x, (*x.shape[:-1], width)).reshape(
            batch, time, -1, _LANES)

    def pad(x):
        if padded == values:
            return x
        return jnp.pad(x, [(0, 0)] * (x.ndim - 1) + [(0, padded - values)])

    def vector(x):
        x = pad(x.astype(_F)).reshape(heads, batch, time, parts, width)
        return x.transpose(1, 2, 3, 0, 4).reshape(batch, time, parts, 1, _LANES)

    def unvector(x):
        x = x.reshape(batch, time, parts, heads, width)
        return x.transpose(3, 0, 1, 2, 4).reshape(heads, batch, time, padded)[..., :values]

    def state(x):
        x = pad(x).reshape(batch, slots, heads, keys, parts, width)
        return x.transpose(0, 1, 4, 3, 2, 5).reshape(batch, slots, parts, keys, _LANES)

    def unstate(x):
        x = x.reshape(batch, slots, parts, keys, heads, width)
        x = x.transpose(0, 1, 4, 3, 2, 5)
        return x.reshape(batch, slots, heads, keys, padded)[..., :values]

    # Padding uses slot zero with q=k=0 and decay=1. Its fp32 state and
    # state cotangent pass through unchanged.
    ids = jnp.maximum(segment_ids - 1, 0)
    common = (columns(q * scale), columns(k), columns(decay),
              columns(beta.astype(_F)[..., None]))
    v = vector(value)
    init = state(initial_state)
    history = (batch, time, parts, keys, _LANES)
    final, out, saved, residual = _sweep(
        _forward, ids, (*common, v, init),
        (init.shape, v.shape, history, v.shape), False)
    dinit, dq, dk, dl, dv, db = _sweep(
        _backward, ids, (*common, vector(dout), state(dfinal_state), saved, residual),
        (init.shape, *(common[0].shape,) * 3, v.shape, v.shape), True)

    def reduce_values(x):
        x = x.reshape(batch, time, keys, heads, width)
        return x.sum(axis=-1).transpose(3, 0, 1, 2)

    def dnorm(x, inv, dx):
        proj = jnp.sum(x * dx, axis=-1, keepdims=True)
        return jnp.where(mask, (dx - x * proj) * inv, 0.)

    dq = dnorm(q, qinv, reduce_values(dq) * scale)
    dk = dnorm(k, kinv, reduce_values(dk))
    dg = jnp.where(mask, reduce_values(dl) * (-5. * sig * (1. - sig) * gain), 0.)
    da = jnp.sum(dg * g, axis=(1, 2, 3))
    dbias = jnp.sum(dg, axis=(1, 2)).reshape(-1)
    return (unvector(out).astype(query.dtype), unstate(final),
            dq.astype(query.dtype), dk.astype(key.dtype),
            unvector(dv).astype(value.dtype), dg.astype(gate.dtype),
            unvector(db).sum(axis=-1).astype(beta.dtype),
            unstate(dinit), da, dbias)

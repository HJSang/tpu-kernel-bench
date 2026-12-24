"""FP32 Kimi Delta Attention with a tiled, analytic reverse recurrence."""

import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


# A lane tracks a (head, batch item, value channel) tuple. All K reductions
# therefore go down columns. There is no communication between lanes in the
# recurrence, even when sequences change at different times in each batch.
_LANES = 128
_TILE = (8, _LANES)
_BLOCK = 16


def _read_slots(state, group, ids):
    slots = [state[s, group] for s in range(state.shape[0])]
    current = slots[0]
    for s in range(1, len(slots)):
        current = jnp.where(ids == s + 1, slots[s], current)
    return slots, current


def _write_slots(state, group, ids, slots, updated):
    for s, old in enumerate(slots):
        state[s, group] = jnp.where(ids == s + 1, updated, old)


def _forward(initial, query, key, decay, beta, segments, value,
             final, output, history, residual):
    @pl.when(pl.program_id(0) == 0)
    def initialize():
        final[...] = initial[...]

    def step(t, _):
        ids = segments[t, :1, :]
        b = beta[t, :1, :]
        k, q, d = key[t], query[t], decay[t]
        for g in range(final.shape[1]):
            slots, before = _read_slots(final, g, ids)
            a = before * d
            history[t, g] = a
            r = value[t, g, :1, :] - jnp.sum(k * a, axis=0, keepdims=True)
            residual[t, g] = jnp.broadcast_to(r, _TILE)
            after = a + k * (b * r)
            _write_slots(final, g, ids, slots, after)
            y = jnp.sum(q * after, axis=0, keepdims=True)
            output[t, g] = jnp.broadcast_to(jnp.where(ids > 0, y, 0.), _TILE)

    lax.fori_loop(0, _BLOCK, step, None)


def _backward(dfinal, query, key, decay, beta, segments, dout, history, residual,
              dinitial, dquery, dkey, dlog_decay, dvalue, dbeta):
    @pl.when(pl.program_id(0) == 0)
    def initialize():
        dinitial[...] = dfinal[...]

    def step(i, _):
        t = _BLOCK - 1 - i
        ids = segments[t, :1, :]
        b = beta[t, :1, :]
        k, q, d = key[t], query[t], decay[t]
        dq = dk = dl = jnp.zeros_like(k)
        db = jnp.zeros_like(b)
        for g in range(dinitial.shape[1]):
            slots, ds = _read_slots(dinitial, g, ids)
            a, r = history[t, g], residual[t, g, :1, :]
            dy = dout[t, g, :1, :]
            dn = jnp.where(ids > 0, ds + q * dy, 0.)
            p = jnp.sum(k * dn, axis=0, keepdims=True)
            dv = b * p
            dvalue[t, g] = jnp.broadcast_to(dv, _TILE)
            da = dn - k * dv
            _write_slots(dinitial, g, ids, slots, d * da)

            # Sum over the value groups here. The remaining channels for
            # each head/batch lie in separate lanes and are summed in XLA.
            br = b * r
            dq = dq + (a + k * br) * dy
            dk = dk + (dn * br - a * dv)
            dl = dl + a * da
            db = db + p * r

        dquery[t] = jnp.where(ids > 0, dq, 0.)
        dkey[t] = dk
        dlog_decay[t] = dl
        dbeta[t] = jnp.broadcast_to(db, _TILE)

    lax.fori_loop(0, _BLOCK, step, None)


def _sweep(kernel, state, xs, outputs, reverse):
    # The state output block stays resident across the ordered grid. The
    # token blocks stream in increasing or decreasing order, respectively.
    count = xs[0].shape[0] // _BLOCK
    fixed = pl.BlockSpec(state.shape, lambda i: (0, 0, 0, 0))

    def stream(x):
        tail = x.shape[1:]
        def index(i):
            return (count - 1 - i if reverse else i,) + (0,) * len(tail)
        return pl.BlockSpec((_BLOCK, *tail), index)

    options = {}
    if jax.default_backend() != "tpu":
        options["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        kernel,
        grid=(count,),
        in_specs=(fixed, *map(stream, xs)),
        out_specs=(fixed, *map(stream, outputs)),
        out_shape=(jax.ShapeDtypeStruct(state.shape, state.dtype), *outputs),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",)),
        **options,
    )(state, *xs)


def _normalize(x):
    x = x.astype(jnp.float32)
    inv = lax.rsqrt(jnp.sum(x * x, axis=-1, keepdims=True) + 1e-6)
    return x * inv, inv


def _norm_vjp(xhat, inv, grad):
    return (grad - xhat * jnp.sum(xhat * grad, axis=-1, keepdims=True)) * inv


def run(query, key, value, gate, beta, initial_state, a_log, delta_time_bias,
        segment_ids, dout, dfinal_state):
    h, b, t, k = query.shape
    s, v = initial_state.shape[1], value.shape[-1]
    width = _LANES // (h * b)
    groups = v // width
    scale = k ** -0.5

    q, qi = _normalize(query)
    kn, ki = _normalize(key)
    rate = jnp.exp(a_log).reshape(h, 1, 1, 1)
    u = gate.astype(jnp.float32) + delta_time_bias.reshape(h, 1, 1, k)
    sig = jax.nn.sigmoid(rate * u)
    decay = jnp.exp(-5. * sig)

    def pack_k(x):
        x = x.transpose(2, 3, 0, 1).reshape(t, k, h * b, 1)
        return jnp.broadcast_to(x, (t, k, h * b, width)).reshape(t, k, _LANES)

    def sum_k(x):
        x = x.reshape(t, k, h, b, width).sum(axis=-1)
        return x.transpose(2, 3, 0, 1)

    def pack_scalar(x):
        x = x.transpose(2, 0, 1).reshape(t, 1, h * b, 1)
        return jnp.broadcast_to(x, (t, 8, h * b, width)).reshape(t, *_TILE)

    def pack_v(x):
        x = x.reshape(h, b, t, groups, width).transpose(2, 3, 0, 1, 4)
        return jnp.broadcast_to(x.reshape(t, groups, 1, _LANES),
                                (t, groups, *_TILE)).astype(jnp.float32)

    def unpack_v(x):
        x = x[:, :, 0, :].reshape(t, groups, h, b, width)
        return x.transpose(2, 3, 0, 1, 4).reshape(h, b, t, v)

    def pack_state(x):
        x = x.reshape(b, s, h, k, groups, width).transpose(1, 4, 3, 2, 0, 5)
        return x.reshape(s, groups, k, _LANES)

    def unpack_state(x):
        x = x.reshape(s, groups, k, h, b, width).transpose(4, 0, 3, 2, 1, 5)
        return x.reshape(b, s, h, k, v)

    shared = (pack_k(q * scale), pack_k(kn), pack_k(decay),
              pack_scalar(beta.astype(jnp.float32)),
              pack_scalar(jnp.broadcast_to(segment_ids, (h, b, t))))
    vs = jax.ShapeDtypeStruct((t, groups, *_TILE), jnp.float32)
    ks = jax.ShapeDtypeStruct((t, k, _LANES), jnp.float32)
    bs = jax.ShapeDtypeStruct((t, *_TILE), jnp.float32)
    hist = jax.ShapeDtypeStruct((t, groups, k, _LANES), jnp.float32)
    final, y, a, r = _sweep(
        _forward, pack_state(initial_state), (*shared, pack_v(value)),
        (vs, hist, vs), False)
    di, dq, dk, dl, dv, db = _sweep(
        _backward, pack_state(dfinal_state), (*shared, pack_v(dout), a, r),
        (ks, ks, ks, vs, bs), True)

    dq = _norm_vjp(q, qi, sum_k(dq) * scale)
    dk = _norm_vjp(kn, ki, sum_k(dk))
    dg = sum_k(dl) * (-5. * rate) * sig * (1. - sig)
    db = db[:, 0, :].reshape(t, h, b, width).sum(axis=-1).transpose(1, 2, 0)
    da_log = jnp.sum(dg * u, axis=(1, 2, 3))
    dbias = jnp.sum(dg, axis=(1, 2)).reshape(-1)
    dtype = query.dtype
    return (unpack_v(y).astype(dtype), unpack_state(final),
            dq.astype(dtype), dk.astype(dtype), unpack_v(dv).astype(dtype),
            dg.astype(dtype), db.astype(dtype), unpack_state(di), da_log, dbias)

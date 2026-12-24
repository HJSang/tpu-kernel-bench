import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6
F32 = jnp.float32
BF16 = jnp.bfloat16
HIGHEST = jax.lax.Precision.HIGHEST


def mm(x, w):
    return jnp.dot(x.astype(BF16), w, preferred_element_type=F32).astype(BF16)


def rms(x, weight):
    xf = x.astype(F32)
    normed = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return (normed * (1.0 + weight.astype(F32))).astype(BF16)


def _gdn_kernel(q_ref, k_ref, v_ref, z_ref, b_ref, a_ref, a_log_ref,
                dt_ref, norm_ref, state_ref, out_state_ref, out_ref):
    i = pl.program_id(0)
    j = pl.program_id(1)
    q = jnp.repeat(q_ref[...].astype(F32), 3, axis=0)
    k = jnp.repeat(k_ref[...].astype(F32), 3, axis=0)
    v = v_ref[...].astype(F32)
    q = q * jax.lax.rsqrt(jnp.sum(q * q, axis=1, keepdims=True) + EPS)
    q = q * (1.0 / jnp.sqrt(F32(128.0)))
    k = k * jax.lax.rsqrt(jnp.sum(k * k, axis=1, keepdims=True) + EPS)
    b_vec = b_ref[i, pl.ds(j * 24, 24)]
    a_vec = a_ref[i, pl.ds(j * 24, 24)]
    a_log = a_log_ref[pl.ds(j * 24, 24)]
    dt = dt_ref[pl.ds(j * 24, 24)]
    beta = jax.nn.sigmoid(b_vec).astype(BF16).astype(F32)
    g = -jnp.exp(a_log.astype(F32)) * jax.nn.softplus(a_vec.astype(F32) + dt.astype(F32))
    state = state_ref[...] * jnp.exp(g)[:, None, None]
    prediction = jnp.sum(k[:, :, None] * state, axis=1)
    delta = (v - prediction) * beta[:, None]
    state = state + k[:, :, None] * delta[:, None, :]
    out_state_ref[...] = state
    core = jnp.sum(q[:, :, None] * state, axis=1).astype(BF16)
    coref = core.astype(F32)
    normed = (coref * jax.lax.rsqrt(jnp.mean(coref * coref, axis=1, keepdims=True) + EPS)).astype(BF16)
    normed = (normed * norm_ref[...][None, :]).astype(BF16)
    gated = (normed.astype(F32) * jax.nn.silu(z_ref[...].astype(F32))).astype(BF16)
    out_ref[...] = gated


def _gdn(act, z, b, a, a_log, dt_bias, o_norm, rec_state):
    batch = act.shape[0]
    q = act[:, :2048].reshape(batch * 16, 128)
    k = act[:, 2048:4096].reshape(batch * 16, 128)
    v = act[:, 4096:].reshape(batch * 48, 128)
    z = z.reshape(batch * 48, 128)
    state = rec_state.reshape(batch * 48, 128, 128)
    shape = jax.ShapeDtypeStruct((batch * 48, 128), BF16)
    state_shape = jax.ShapeDtypeStruct(state.shape, F32)

    def q_index(i, j):
        return (i * 2 + j, 0)

    def v_index(i, j):
        return (i * 2 + j, 0)

    def state_index(i, j):
        return (i * 2 + j, 0, 0)

    def whole_index(i, j):
        return (0,) * b.ndim

    def vector_index(i, j):
        return (0,)

    specs = [
        pl.BlockSpec((8, 128), q_index), pl.BlockSpec((8, 128), q_index),
        pl.BlockSpec((24, 128), v_index), pl.BlockSpec((24, 128), v_index),
        pl.BlockSpec(b.shape, whole_index), pl.BlockSpec(a.shape, whole_index),
        pl.BlockSpec(a_log.shape, vector_index), pl.BlockSpec(dt_bias.shape, vector_index),
        pl.BlockSpec(o_norm.shape, vector_index), pl.BlockSpec((24, 128, 128), state_index),
    ]
    out_specs = [pl.BlockSpec((24, 128, 128), state_index), pl.BlockSpec((24, 128), v_index)]
    args = (q, k, v, z, b, a, a_log, dt_bias, o_norm, state)
    if jax.default_backend() == "tpu":
        new_state, gated = pl.pallas_call(
            _gdn_kernel, grid=(batch, 2), in_specs=specs, out_specs=out_specs,
            out_shape=(state_shape, shape))(*args)
    else:
        new_state, gated = pl.pallas_call(
            _gdn_kernel, grid=(batch, 2), in_specs=specs, out_specs=out_specs,
            out_shape=(state_shape, shape), interpret=pltpu.InterpretParams())(*args)
    return new_state.reshape(rec_state.shape), gated.reshape(batch, 6144)


def run(hidden, conv_state, rec_state, input_norm, post_norm, w_qkv, w_z, w_b, w_a,
        conv_w, a_log, dt_bias, o_norm, w_out, w_gate, w_up, w_down):
    batch = hidden.shape[0]
    n = rms(hidden, input_norm)
    qkv, z = mm(n, w_qkv), mm(n, w_z)
    b, a = mm(n, w_b), mm(n, w_a)

    raw = jnp.concatenate([conv_state.astype(BF16), qkv[:, None]], axis=1)
    conv = jnp.einsum("btc,ct->bc", raw, conv_w, preferred_element_type=F32).astype(BF16)
    act = jax.nn.silu(conv).astype(BF16)
    state, gated = _gdn(act, z, b, a, a_log, dt_bias, o_norm, rec_state)

    h = (hidden + mm(gated, w_out)).astype(BF16)
    n = rms(h, post_norm)
    activated = (jax.nn.silu(mm(n, w_gate)) * mm(n, w_up)).astype(BF16)
    h = (h + mm(activated, w_down)).astype(BF16)
    return h, raw[:, 1:].astype(F32), state

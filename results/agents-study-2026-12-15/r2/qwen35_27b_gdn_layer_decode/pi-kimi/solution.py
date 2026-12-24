"""Qwen3.5 GDN decode layer, with a single-pass recurrent-state update."""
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


def l2norm(x):
    return x * jax.lax.rsqrt(jnp.sum(x * x, axis=-1, keepdims=True) + EPS)


def _state_kernel(q_ref, k_ref, v_ref, beta_ref, decay_ref, state_ref, core_ref, out_ref):
    b, hg = pl.program_id(0), pl.program_id(1)
    for i in range(8):
        q = q_ref[0, 0, i, :]
        k = k_ref[0, 0, i, :]
        v = v_ref[0, 0, i, :]
        beta = beta_ref[b, hg, i]
        decay = decay_ref[b, hg, i]
        state = state_ref[0, 0, i, :, :] * decay
        projected = jnp.dot(jnp.stack([q, k]), state, precision=HIGHEST)
        prediction = projected[1]
        delta = (v - prediction) * beta
        state = state + k[:, None] * delta[None, :]
        core = (projected[0] + jnp.sum(q * k) * delta).astype(BF16)
        core_ref[0, 0, i, :] = core
        out_ref[0, 0, i, :, :] = state


def state_step(q, k, v, beta, decay, state):
    batch = q.shape[0]
    if batch == 8:
        state = state * decay[..., None, None]
        prediction = jnp.einsum("bhk,bhkv->bhv", k, state, precision=HIGHEST)
        delta = (v - prediction) * beta[..., None]
        state = state + k[..., :, None] * delta[..., None, :]
        core = jnp.einsum("bhk,bhkv->bhv", q, state, precision=HIGHEST).astype(BF16)
        return core, state
    q = q.reshape(batch, 6, 8, 128)
    k = k.reshape(batch, 6, 8, 128)
    v = v.reshape(batch, 6, 8, 128)
    beta = beta.reshape(batch, 6, 8)
    decay = decay.reshape(batch, 6, 8)
    state = state.reshape(batch, 6, 8, 128, 128)
    vector_spec = pl.BlockSpec((1, 1, 8, 128), lambda b, h: (b, h, 0, 0))
    state_spec = pl.BlockSpec((1, 1, 8, 128, 128), lambda b, h: (b, h, 0, 0, 0))
    full_spec = pl.BlockSpec((batch, 6, 8), lambda b, h: (0, 0, 0))
    core, state = pl.pallas_call(
        _state_kernel,
        grid=(batch, 6),
        in_specs=[vector_spec, vector_spec, vector_spec, full_spec, full_spec, state_spec],
        out_specs=[vector_spec, state_spec],
        out_shape=(jax.ShapeDtypeStruct(q.shape, BF16), jax.ShapeDtypeStruct(state.shape, F32)),
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else None,
    )(q, k, v, beta, decay, state)
    return core.reshape(batch, 48, 128), state.reshape(batch, 48, 128, 128)


def run(hidden, conv_state, rec_state, input_norm, post_norm, w_qkv, w_z, w_b, w_a,
        conv_w, a_log, dt_bias, o_norm, w_out, w_gate, w_up, w_down):
    batch = hidden.shape[0]
    n = rms(hidden, input_norm)
    qkv, z = mm(n, w_qkv), mm(n, w_z).reshape(batch, 48, 128)
    b, a = mm(n, w_b), mm(n, w_a)

    raw = jnp.concatenate([conv_state.astype(BF16), qkv[:, None]], axis=1)
    conv = jnp.einsum("btc,ct->bc", raw, conv_w, preferred_element_type=F32).astype(BF16)
    act = jax.nn.silu(conv).astype(BF16)
    q = act[:, :2048].reshape(batch, 16, 128).astype(F32)
    k = act[:, 2048:4096].reshape(batch, 16, 128).astype(F32)
    v = act[:, 4096:].reshape(batch, 48, 128).astype(F32)
    q, k = jnp.repeat(q, 3, axis=1), jnp.repeat(k, 3, axis=1)
    q, k = l2norm(q) / jnp.sqrt(F32(128.0)), l2norm(k)
    beta = jax.nn.sigmoid(b).astype(BF16).astype(F32)
    g = -jnp.exp(a_log.astype(F32)) * jax.nn.softplus(a.astype(F32) + dt_bias.astype(F32))

    core, state = state_step(q, k, v, beta, jnp.exp(g), rec_state)

    coref = core.astype(F32)
    normed = (coref * jax.lax.rsqrt(jnp.mean(coref * coref, axis=-1, keepdims=True) + EPS)).astype(BF16)
    normed = (normed * o_norm).astype(BF16)
    gated = (normed.astype(F32) * jax.nn.silu(z.astype(F32))).astype(BF16)
    h = (hidden + mm(gated.reshape(batch, 6144), w_out)).astype(BF16)

    n = rms(h, post_norm)
    activated = (jax.nn.silu(mm(n, w_gate)) * mm(n, w_up)).astype(BF16)
    h = (h + mm(activated, w_down)).astype(BF16)
    return h, raw[:, 1:].astype(F32), state

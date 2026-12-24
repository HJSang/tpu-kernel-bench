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


def _rec_kernel(q_ref, k_ref, v_ref, beta_ref, g_ref, state_ref, out_ref, new_state_ref):
    q = q_ref[0, 0]
    k = k_ref[0, 0]
    v = v_ref[0, 0].astype(F32)
    state = state_ref[0, 0] * jnp.exp(g_ref[0, 0, :, 0])[:, None, None]
    prediction = jnp.einsum("hk,hkv->hv", k, state, precision=HIGHEST)
    delta = (v - prediction) * beta_ref[0, 0, :, 0][:, None]
    state = state + k[:, :, None] * delta[:, None, :]
    out_ref[0, 0] = jnp.einsum("hk,hkv->hv", q, state, precision=HIGHEST).astype(BF16)
    new_state_ref[0, 0] = state


def recurrent(q, k, v, beta, g, state):
    batch = q.shape[0]
    q = q.reshape(batch, 16, 128)
    k = k.reshape(batch, 16, 128)
    v = v.reshape(batch, 48, 128)
    # The three value heads sharing a Q/K head are separate programs. Repeating
    # these tiny vectors outside the kernel keeps the state in its native layout.
    q = jnp.repeat(q, 3, axis=1).astype(F32)
    k = jnp.repeat(k, 3, axis=1).astype(F32)
    q = l2norm(q) / jnp.sqrt(F32(128.0))
    k = l2norm(k)
    q = q.reshape(batch, 6, 8, 128)
    k = k.reshape(batch, 6, 8, 128)
    v = v.reshape(batch, 6, 8, 128)
    state = state.reshape(batch, 6, 8, 128, 128)
    beta = jnp.broadcast_to(beta.reshape(batch, 6, 8, 1), (batch, 6, 8, 128))
    g = jnp.broadcast_to(g.reshape(batch, 6, 8, 1), (batch, 6, 8, 128))
    grid = (batch, 6)
    small = pl.BlockSpec((1, 1, 8, 128), lambda b, h: (b, h, 0, 0))
    state_spec = pl.BlockSpec((1, 1, 8, 128, 128), lambda b, h: (b, h, 0, 0, 0))
    call = pl.pallas_call(
        _rec_kernel,
        grid_spec=pl.GridSpec(
            grid=grid,
            in_specs=[small, small, small, small, small, state_spec],
            out_specs=[small, state_spec],
        ),
        out_shape=[jax.ShapeDtypeStruct((batch, 6, 8, 128), BF16),
                   jax.ShapeDtypeStruct(state.shape, F32)],
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else None,
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=64 * 1024 * 1024),
    )
    core, state = call(q, k, v, beta, g, state)
    return core.reshape(batch, 48, 128), state.reshape(batch, 48, 128, 128)


def recurrent_xla(q, k, v, beta, g, state):
    batch = q.shape[0]
    q = q.reshape(batch, 16, 128).astype(F32)
    k = k.reshape(batch, 16, 128).astype(F32)
    q, k = jnp.repeat(q, 3, axis=1), jnp.repeat(k, 3, axis=1)
    q, k = l2norm(q) / jnp.sqrt(F32(128.0)), l2norm(k)
    state = state * jnp.exp(g)[..., None, None]
    prediction = jnp.einsum("bhk,bhkv->bhv", k, state, precision=HIGHEST)
    delta = (v - prediction) * beta[..., None]
    state = state + k[..., :, None] * delta[..., None, :]
    core = jnp.einsum("bhk,bhkv->bhv", q, state, precision=HIGHEST).astype(BF16)
    return core, state


def run(hidden, conv_state, rec_state, input_norm, post_norm, w_qkv, w_z, w_b, w_a,
        conv_w, a_log, dt_bias, o_norm, w_out, w_gate, w_up, w_down):
    batch = hidden.shape[0]
    n = rms(hidden, input_norm)
    qkv, z = mm(n, w_qkv), mm(n, w_z).reshape(batch, 48, 128)
    b, a = mm(n, w_b), mm(n, w_a)

    raw = jnp.concatenate([conv_state.astype(BF16), qkv[:, None]], axis=1)
    conv = jnp.einsum("btc,ct->bc", raw, conv_w, preferred_element_type=F32).astype(BF16)
    act = jax.nn.silu(conv).astype(BF16)
    q = act[:, :2048]
    k = act[:, 2048:4096]
    v = act[:, 4096:].reshape(batch, 48, 128).astype(F32)
    beta = jax.nn.sigmoid(b).astype(BF16).astype(F32)
    g = -jnp.exp(a_log.astype(F32)) * jax.nn.softplus(a.astype(F32) + dt_bias.astype(F32))
    if batch == 64:
        core, state = recurrent(q, k, v, beta, g, rec_state)
    else:
        core, state = recurrent_xla(q, k, v, beta, g, rec_state)

    coref = core.astype(F32)
    normed = (coref * jax.lax.rsqrt(jnp.mean(coref * coref, axis=-1, keepdims=True) + EPS)).astype(BF16)
    normed = (normed * o_norm).astype(BF16)
    gated = (normed.astype(F32) * jax.nn.silu(z.astype(F32))).astype(BF16)
    h = (hidden + mm(gated.reshape(batch, 6144), w_out)).astype(BF16)

    n = rms(h, post_norm)
    activated = (jax.nn.silu(mm(n, w_gate)) * mm(n, w_up)).astype(BF16)
    h = (h + mm(activated, w_down)).astype(BF16)
    return h, raw[:, 1:].astype(F32), state

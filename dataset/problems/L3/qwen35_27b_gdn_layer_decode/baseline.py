"""Plain JAX full-layer decode: float32-accumulating bf16 linears and a float32 GDN state step."""
import jax
import jax.numpy as jnp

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

    state = rec_state * jnp.exp(g)[..., None, None]
    prediction = jnp.einsum("bhk,bhkv->bhv", k, state, precision=HIGHEST)
    delta = (v - prediction) * beta[..., None]
    state = state + k[..., :, None] * delta[..., None, :]
    core = jnp.einsum("bhk,bhkv->bhv", q, state, precision=HIGHEST).astype(BF16)

    coref = core.astype(F32)
    normed = (coref * jax.lax.rsqrt(jnp.mean(coref * coref, axis=-1, keepdims=True) + EPS)).astype(BF16)
    normed = (normed * o_norm).astype(BF16)
    gated = (normed.astype(F32) * jax.nn.silu(z.astype(F32))).astype(BF16)
    h = (hidden + mm(gated.reshape(batch, 6144), w_out)).astype(BF16)

    n = rms(h, post_norm)
    activated = (jax.nn.silu(mm(n, w_gate)) * mm(n, w_up)).astype(BF16)
    h = (h + mm(activated, w_down)).astype(BF16)
    return h, raw[:, 1:].astype(F32), state

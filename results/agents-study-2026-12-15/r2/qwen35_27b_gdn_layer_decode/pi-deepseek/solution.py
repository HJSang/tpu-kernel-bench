"""Qwen3.5-27B GDN decoder layer, decode: bf16 linears with float32 accumulation and a
reduced-pass GDN state step: the state is streamed from HBM once for a single dot that yields
both projections, and once more for the fused update, instead of six passes as in the naive form."""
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
    qkv = mm(n, w_qkv)
    z = mm(n, w_z).reshape(batch, 48, 128)
    b = mm(n, w_b)
    a = mm(n, w_a)

    raw = jnp.concatenate([conv_state.astype(BF16), qkv[:, None]], axis=1)
    conv = jnp.einsum("btc,ct->bc", raw, conv_w, preferred_element_type=F32).astype(BF16)
    act = jax.nn.silu(conv).astype(BF16)
    q = act[:, :2048].reshape(batch, 16, 128)
    k = act[:, 2048:4096].reshape(batch, 16, 128)
    v = act[:, 4096:].reshape(batch, 48, 128)
    q = jnp.repeat(q, 3, axis=1)
    k = jnp.repeat(k, 3, axis=1)
    qf = l2norm(q.astype(F32)) / jnp.sqrt(jnp.asarray(128.0, F32))
    kf = l2norm(k.astype(F32))
    vf = v.astype(F32)
    beta = jax.nn.sigmoid(b).astype(BF16).astype(F32)
    g = -jnp.exp(a_log.astype(F32)) * jax.nn.softplus(a.astype(F32) + dt_bias.astype(F32))

    # The decay is a per-head scalar, so fold it into the projection vectors instead of the state:
    # pred = dec * (k @ S), o_pre = dec * (q @ S).  Both projections are one dot, so the state is
    # streamed from HBM exactly once here.
    dec = jnp.exp(g)
    decv = dec[..., None]
    kd = kf * decv
    qd = qf * decv
    jk = jnp.stack([kd, qd], axis=-2)
    proj = jnp.einsum("bhjk,bhkv->bhjv", jk, rec_state, precision=HIGHEST)
    pred = proj[:, :, 0, :]
    qs = proj[:, :, 1, :]
    delta = (vf - pred) * beta[..., None]
    qk = jnp.sum(qf * kf, axis=-1)
    core = (qs + qk[..., None] * delta).astype(BF16)
    # One fused elementwise pass: read the state once, write the new state once.
    state = rec_state * dec[..., None, None] + kf[..., :, None] * delta[..., None, :]

    coref = core.astype(F32)
    normed = (coref * jax.lax.rsqrt(jnp.mean(coref * coref, axis=-1, keepdims=True) + EPS)).astype(BF16)
    normed = (normed * o_norm).astype(BF16)
    gated = (normed.astype(F32) * jax.nn.silu(z.astype(F32))).astype(BF16)
    h = (hidden + mm(gated.reshape(batch, 6144), w_out)).astype(BF16)

    n = rms(h, post_norm)
    activated = (jax.nn.silu(mm(n, w_gate)) * mm(n, w_up)).astype(BF16)
    h = (h + mm(activated, w_down)).astype(BF16)
    return h, raw[:, 1:].astype(F32), state

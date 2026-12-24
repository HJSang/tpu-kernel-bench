"""Qwen3.5-27B GDN decoder layer, decode: same math as the plain-JAX baseline, fewer passes over the
float32 recurrent state.

The recurrent step is rewritten so the state is streamed twice (one read for both matvecs, one
read-modify-write for the update) instead of five times:

  S' = d*S,  pred = k.S' = d*(k.S),  delta = beta*(v - pred),  S_new = d*S + k (x) delta
  core = q.S_new = d*(q.S) + (q.k) * delta

so both q.S and k.S come from one batched matvec of the *un-decayed* state (concatenated on the head
axis) and core never re-reads the updated state. Tensor traffic is otherwise identical to the
baseline, and every bf16 rounding point of the contract is preserved.
"""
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
    cw = conv_w.astype(F32)
    raww = raw.astype(F32)
    conv = (raww[:, 0, :] * cw[:, 0] + raww[:, 1, :] * cw[:, 1]
            + raww[:, 2, :] * cw[:, 2] + raww[:, 3, :] * cw[:, 3]).astype(BF16)
    act = jax.nn.silu(conv).astype(BF16)
    q = act[:, :2048].reshape(batch, 16, 128).astype(F32)
    k = act[:, 2048:4096].reshape(batch, 16, 128).astype(F32)
    v = act[:, 4096:].reshape(batch, 48, 128).astype(F32)
    q, k = jnp.repeat(q, 3, axis=1), jnp.repeat(k, 3, axis=1)
    q, k = l2norm(q) / jnp.sqrt(F32(128.0)), l2norm(k)

    beta = jax.nn.sigmoid(b).astype(BF16).astype(F32)
    g = -jnp.exp(a_log.astype(F32)) * jax.nn.softplus(a.astype(F32) + dt_bias.astype(F32))
    d = jnp.exp(g)  # [batch, 48] f32

    # one read of the state for both matvecs
    qk2 = jnp.concatenate([k, q], axis=-1).reshape(batch, 48, 2, 128)
    proj = jnp.einsum("bhik,bhkv->bhiv", qk2, rec_state, precision=HIGHEST)
    delta = beta[..., None] * (v - d[..., None] * proj[:, :, 0, :])
    qk = jnp.sum(q * k, axis=-1)
    core = (d[..., None] * proj[:, :, 1, :] + qk[..., None] * delta).astype(BF16)
    # one read + one write of the state
    state = d[..., None, None] * rec_state + k[..., :, None] * delta[..., None, :]

    coref = core.astype(F32)
    normed = (coref * jax.lax.rsqrt(jnp.mean(coref * coref, axis=-1, keepdims=True) + EPS)).astype(BF16)
    normed = (normed * o_norm).astype(BF16)
    gated = (normed.astype(F32) * jax.nn.silu(z.astype(F32))).astype(BF16)
    h = (hidden + mm(gated.reshape(batch, 6144), w_out)).astype(BF16)

    n = rms(h, post_norm)
    activated = (jax.nn.silu(mm(n, w_gate)) * mm(n, w_up)).astype(BF16)
    h = (h + mm(activated, w_down)).astype(BF16)
    return h, raw[:, 1:].astype(F32), state

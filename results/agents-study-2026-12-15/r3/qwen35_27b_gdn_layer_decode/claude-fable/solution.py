"""Qwen3.5-27B GDN decoder layer, decode step.

The dense linears are weight-streaming bound and stay on XLA's bf16 MXU path, exactly as in the
baseline. The recurrent step is restructured so the 128x128 float32 states cross HBM as few times as
possible: the baseline materializes `S*exp(g)`, reads it for `k@S`, reads+writes it for the rank-1
update and reads the result again for `q@S`. Here one float32 (HIGHEST) batched product of the stacked
[k; q] rows with the *input* state gives both projections, and the decay and rank-1 update are a single
fused elementwise pass:

    S1 = e*S                      (e = exp(g), a per-head scalar)
    k@S1 = e*(k@S)
    S2 = S1 + outer(k, delta)     delta = beta*(v - k@S1)
    q@S2 = e*(q@S) + (q.k)*delta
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


def silu_bf16(x):
    """bf16(silu(x)) for bf16 x, evaluated in float32 and rounded once."""
    xf = x.astype(F32)
    return (xf * jax.nn.sigmoid(xf)).astype(BF16)


def run(hidden, conv_state, rec_state, input_norm, post_norm, w_qkv, w_z, w_b, w_a,
        conv_w, a_log, dt_bias, o_norm, w_out, w_gate, w_up, w_down):
    batch = hidden.shape[0]
    n = rms(hidden, input_norm)
    qkv, z = mm(n, w_qkv), mm(n, w_z).reshape(batch, 48, 128)
    b, a = mm(n, w_b), mm(n, w_a)

    # Depthwise causal conv over the four-row window: four exact bf16*bf16 products summed in float32.
    hist = conv_state.astype(BF16)
    cw = conv_w.astype(F32)
    conv = (hist[:, 0].astype(F32) * cw[:, 0] + hist[:, 1].astype(F32) * cw[:, 1]
            + hist[:, 2].astype(F32) * cw[:, 2] + qkv.astype(F32) * cw[:, 3]).astype(BF16)
    new_conv_state = jnp.concatenate([hist[:, 1:], qkv[:, None]], axis=1).astype(F32)

    act = silu_bf16(conv).astype(F32)
    q = l2norm(act[:, :2048].reshape(batch, 16, 128)) * F32(128.0 ** -0.5)
    k = l2norm(act[:, 2048:4096].reshape(batch, 16, 128))
    qk = jnp.sum(q * k, axis=-1)                                   # [B,16]
    v = act[:, 4096:].reshape(batch, 48, 128)
    kq = jnp.repeat(jnp.stack([k, q], axis=2), 3, axis=1)          # [B,48,2,128]
    k = kq[:, :, 0]
    qk = jnp.repeat(qk, 3, axis=1)                                 # [B,48]

    beta = jax.nn.sigmoid(b.astype(F32)).astype(BF16).astype(F32)
    g = -jnp.exp(a_log.astype(F32)) * jax.nn.softplus(a.astype(F32) + dt_bias.astype(F32))
    decay = jnp.exp(g)                                             # [B,48]

    # One read of the incoming state for both projections.
    proj = jnp.einsum("bhjk,bhkv->bhjv", kq, rec_state, precision=HIGHEST)
    proj = proj * decay[..., None, None]
    delta = (v - proj[:, :, 0]) * beta[..., None]                  # [B,48,128]
    # One fused read+write pass: decay and rank-1 update.
    state = rec_state * decay[..., None, None] + k[..., :, None] * delta[..., None, :]
    core = (proj[:, :, 1] + qk[..., None] * delta).astype(BF16)

    coref = core.astype(F32)
    normed = (coref * jax.lax.rsqrt(jnp.mean(coref * coref, axis=-1, keepdims=True) + EPS)).astype(BF16)
    normed = (normed.astype(F32) * o_norm.astype(F32)).astype(BF16)
    zf = z.astype(F32)
    gated = (normed.astype(F32) * (zf * jax.nn.sigmoid(zf))).astype(BF16)
    h = (hidden + mm(gated.reshape(batch, 6144), w_out)).astype(BF16)

    n = rms(h, post_norm)
    activated = (silu_bf16(mm(n, w_gate)).astype(F32) * mm(n, w_up).astype(F32)).astype(BF16)
    h = (h + mm(activated, w_down)).astype(BF16)
    return h, new_conv_state, state

"""Qwen3.5-27B GDN decoder layer, decode: XLA weight-streaming linears plus a reduced-pass state step.

The weight-streaming matmuls are the baseline's (HBM-bandwidth bound). The recurrent step is rewritten so
the 128x128 float32 states are read by one stacked [k; q] batched matmul and one fused update:

    kS, qS = [k; q] @ S                      (old state, one dot_general, HIGHEST like the baseline)
    delta  = beta * (v - e^g * kS)
    S'     = e^g * S + outer(k, delta)       (one fused elementwise pass: one read, one write)
    o      = q @ S' = e^g * qS + (q.k) * delta

which removes the separate decay pass and the second state matmul. The depthwise 4-tap convolution is a
fused elementwise sum instead of a 10240-way batched dot.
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


def silu32(x):
    xf = x.astype(F32)
    return xf * jax.nn.sigmoid(xf)


def run(hidden, conv_state, rec_state, input_norm, post_norm, w_qkv, w_z, w_b, w_a,
        conv_w, a_log, dt_bias, o_norm, w_out, w_gate, w_up, w_down):
    batch = hidden.shape[0]
    n = rms(hidden, input_norm)
    qkv, z = mm(n, w_qkv), mm(n, w_z).reshape(batch, 48, 128)
    b, a = mm(n, w_b), mm(n, w_a)

    # Depthwise causal conv over the four-row window, as a fused elementwise sum (bf16 products are
    # exact in float32). History rows are rounded to bf16 first, as the contract's window cast does.
    hist = conv_state.astype(BF16).astype(F32)
    qkv32 = qkv.astype(F32)
    cw = conv_w.astype(F32)
    conv = (hist[:, 0] * cw[:, 0] + hist[:, 1] * cw[:, 1] + hist[:, 2] * cw[:, 2]
            + qkv32 * cw[:, 3]).astype(BF16)
    new_conv_state = jnp.concatenate([hist[:, 1:], qkv32[:, None]], axis=1)
    act = silu32(conv).astype(BF16).astype(F32)

    q = act[:, :2048].reshape(batch, 16, 128)
    k = act[:, 2048:4096].reshape(batch, 16, 128)
    v = act[:, 4096:].reshape(batch, 48, 128)
    q, k = l2norm(q) * F32(128.0 ** -0.5), l2norm(k)
    qk = jnp.repeat(jnp.sum(q * k, axis=-1), 3, axis=1)                 # [B,48]
    kq = jnp.repeat(jnp.stack([k, q], axis=2), 3, axis=1)               # [B,48,2,128]
    k48 = jnp.repeat(k, 3, axis=1)                                      # [B,48,128]

    beta = jax.nn.sigmoid(b.astype(F32)).astype(BF16).astype(F32)
    g = -jnp.exp(a_log.astype(F32)) * jax.nn.softplus(a.astype(F32) + dt_bias.astype(F32))
    eg = jnp.exp(g)                                                     # [B,48]

    # One batched matmul reads the old state for both k@S and q@S.
    kqs = jax.lax.dot_general(kq, rec_state, (((3,), (2,)), ((0, 1), (0, 1))),
                              precision=HIGHEST, preferred_element_type=F32)   # [B,48,2,128]
    ks, qs = kqs[:, :, 0], kqs[:, :, 1]
    delta = beta[..., None] * (v - eg[..., None] * ks)                  # [B,48,128]
    # One fused pass: decay and rank-1 update together.
    state = rec_state * eg[..., None, None] + k48[..., :, None] * delta[..., None, :]
    core = (eg[..., None] * qs + qk[..., None] * delta).astype(BF16)

    coref = core.astype(F32)
    normed = (coref * jax.lax.rsqrt(jnp.mean(coref * coref, axis=-1, keepdims=True) + EPS)).astype(BF16)
    normed = (normed.astype(F32) * o_norm.astype(F32)).astype(BF16)
    gated = (normed.astype(F32) * silu32(z)).astype(BF16)
    h = (hidden.astype(F32) + mm(gated.reshape(batch, 6144), w_out).astype(F32)).astype(BF16)

    n = rms(h, post_norm)
    activated = silu32(mm(n, w_gate)).astype(BF16)
    activated = (activated.astype(F32) * mm(n, w_up).astype(F32)).astype(BF16)
    h = (h.astype(F32) + mm(activated, w_down).astype(F32)).astype(BF16)
    return h, new_conv_state, state

"""Qwen3.5-27B GDN decoder layer, decode: plain JAX with the recurrent step restructured for HBM traffic.

The weight-streaming matmuls are already HBM-bound under XLA and are kept as in the baseline. What scales
with batch is the float32 recurrent state (48*128*128 f32 per token). The baseline walks it about six
times (decay, k@S, rank-1 update, q@S). Here both projections are taken from the *old* state in one
batched f32 dot, and the new state is written by one fused elementwise pass:

    [p; c]  = [k; q] @ S                      (one read of S)
    delta   = beta * (v - e^g p)
    S'      = e^g S + outer(k, delta)         (one read, one write)
    o       = q @ S' = e^g c + (q.k) delta    (no further pass over the state)
"""
import math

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


def rep3(x):
    """repeat_interleave(3) over the head axis (axis 1) as a broadcast: [B,16,...] -> [B,48,...]."""
    b, h = x.shape[:2]
    rest = x.shape[2:]
    return jnp.broadcast_to(x[:, :, None], (b, h, 3) + rest).reshape((b, h * 3) + rest)


def run(hidden, conv_state, rec_state, input_norm, post_norm, w_qkv, w_z, w_b, w_a,
        conv_w, a_log, dt_bias, o_norm, w_out, w_gate, w_up, w_down):
    batch = hidden.shape[0]
    n = rms(hidden, input_norm)
    qkv, z = mm(n, w_qkv), mm(n, w_z).reshape(batch, 48, 128)
    b, a = mm(n, w_b), mm(n, w_a)

    # Depthwise causal conv over the four-row bf16 window, as one fused elementwise pass (f32 accumulate).
    hist = conv_state.astype(BF16)
    cw = conv_w.astype(F32)
    conv = (hist[:, 0].astype(F32) * cw[:, 0] + hist[:, 1].astype(F32) * cw[:, 1]
            + hist[:, 2].astype(F32) * cw[:, 2] + qkv.astype(F32) * cw[:, 3]).astype(BF16)
    new_conv_state = jnp.concatenate([hist[:, 1:], qkv[:, None]], axis=1).astype(F32)

    act = jax.nn.silu(conv.astype(F32)).astype(BF16)
    q = act[:, :2048].reshape(batch, 16, 128).astype(F32)
    k = act[:, 2048:4096].reshape(batch, 16, 128).astype(F32)
    v = act[:, 4096:].reshape(batch, 48, 128).astype(F32)
    q = l2norm(q) * F32(1.0 / math.sqrt(128.0))
    k = l2norm(k)
    qk_dot = rep3(jnp.sum(q * k, axis=-1, keepdims=True))            # [B,48,1]
    k48 = rep3(k)                                                    # [B,48,128]
    kq = rep3(jnp.stack([k, q], axis=2))                             # [B,48,2,128]

    beta = jax.nn.sigmoid(b.astype(F32)).astype(BF16).astype(F32)
    g = -jnp.exp(a_log.astype(F32)) * jax.nn.softplus(a.astype(F32) + dt_bias.astype(F32))
    decay = jnp.exp(g)[..., None]                                    # [B,48,1]

    # One f32 pass over the old state for both projections.
    proj = jnp.einsum("bhjk,bhkv->bhjv", kq, rec_state, precision=HIGHEST)
    prediction = proj[:, :, 0] * decay
    delta = (v - prediction) * beta[..., None]
    core = (proj[:, :, 1] * decay + qk_dot * delta).astype(BF16)
    # One fused read+write pass for the new state.
    state = rec_state * decay[..., None] + k48[..., :, None] * delta[..., None, :]

    coref = core.astype(F32)
    normed = (coref * jax.lax.rsqrt(jnp.mean(coref * coref, axis=-1, keepdims=True) + EPS)).astype(BF16)
    normed = (normed.astype(F32) * o_norm.astype(F32)).astype(BF16)
    gated = (normed.astype(F32) * jax.nn.silu(z.astype(F32))).astype(BF16)
    h = (hidden + mm(gated.reshape(batch, 6144), w_out)).astype(BF16)

    n = rms(h, post_norm)
    gate = jax.nn.silu(mm(n, w_gate).astype(F32)).astype(BF16)
    activated = (gate.astype(F32) * mm(n, w_up).astype(F32)).astype(BF16)
    h = (h + mm(activated, w_down)).astype(BF16)
    return h, new_conv_state, state

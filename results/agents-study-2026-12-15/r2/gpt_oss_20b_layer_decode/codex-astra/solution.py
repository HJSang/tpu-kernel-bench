"""One-token GPT-OSS layer with batch-level expert skipping for small batches."""

import math

import jax
import jax.numpy as jnp
import numpy as np

BF16 = jnp.bfloat16
F32 = jnp.float32


def mm(a, w):
    return jnp.dot(a, w, preferred_element_type=F32).astype(BF16)


def rms(x, weight):
    x = x.astype(F32)
    scale = jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + 1e-5)
    return (weight * (x * scale)).astype(BF16)


def rope_tables(positions):
    # Compute the 32 position-independent YaRN frequencies once at trace time.
    def correction(rotations):
        return 32 * math.log(4096 / (2 * math.pi * rotations)) / math.log(150000)

    j = np.arange(32, dtype=np.float32)
    lo, hi = max(correction(32), 0.0), min(correction(1), 63.0)
    ramp = np.clip((j - lo) / (hi - lo), 0.0, 1.0)
    freq = 150000.0 ** (j / 32)
    inv = (1.0 - ramp) / freq + ramp / (32.0 * freq)
    angle = positions.astype(F32)[:, None, None] * jnp.asarray(inv, dtype=F32)
    factor = 1.0 + 0.1 * math.log(32.0)
    return (factor * jnp.cos(angle)).astype(BF16), (factor * jnp.sin(angle)).astype(BF16)


def rotate(x, cos, sin):
    a, b = jnp.split(x, 2, axis=-1)
    return jnp.concatenate((a * cos - b * sin, b * cos + a * sin), axis=-1)


def attention(q, k, v, k_cache, v_cache, lengths, sinks):
    # Leave both cache dots at their native, tile-aligned context length.
    # The new token and the sink participate in the same max and normalizer.
    scale = jnp.asarray(0.125, BF16)
    scores = jnp.einsum("bkgd,bckd->bkgc", q, k_cache, preferred_element_type=F32)
    scores = scores.astype(BF16) * scale
    visible = jnp.arange(k_cache.shape[1]) < lengths[:, None]
    scores = jnp.where(visible[:, None, None, :], scores, -jnp.inf)
    new = jnp.einsum("bkgd,bkd->bkg", q, k, preferred_element_type=F32)
    new = new.astype(BF16) * scale
    sink = sinks.reshape(q.shape[1:3])
    peak = jnp.maximum(scores.max(axis=-1), jnp.maximum(new, sink))

    # Subtraction rounds to bf16. The maximum of the shifted logits is
    # already zero, so softmax needs only a sum reduction here.
    numer = jnp.exp((scores - peak[..., None]).astype(F32))
    new_numer = jnp.exp((new - peak).astype(F32))
    sink_numer = jnp.exp((sink - peak).astype(F32))
    denom = numer.sum(axis=-1) + (new_numer + sink_numer)
    probs = (numer / denom[..., None]).astype(BF16)
    new_prob = (new_numer / denom).astype(BF16)
    cached = jnp.einsum("bkgc,bckd->bkgd", probs, v_cache, preferred_element_type=F32)
    current = new_prob.astype(F32)[..., None] * v.astype(F32)[:, :, None, :]
    return (cached + current).astype(BF16)


def experts(z, indices, weights, w_gate_up, b_gate_up, w_down, b_down):
    n = w_gate_up.shape[0]
    sparse = z.shape[0] <= 8
    if sparse:
        active = jnp.any(indices[..., None] == jnp.arange(n), axis=(0, 1))

    def add_expert(acc, e):
        route = jnp.sum(jnp.where(indices == e, weights, 0.0), axis=1)
        gu = mm(z, w_gate_up[e]) + b_gate_up[e]
        gate = jnp.minimum(gu[:, 0::2], 7.0)
        up = jnp.clip(gu[:, 1::2], -7.0, 7.0)
        arg = (gate.astype(F32) * 1.702).astype(BF16)
        glu = gate * jax.nn.sigmoid(arg.astype(F32)).astype(BF16)
        out = mm((up + 1.0) * glu, w_down[e]) + b_down[e]
        return acc + (out * route[:, None]).astype(BF16)

    moe = jnp.zeros_like(z)
    for e in range(n):
        if sparse:
            # Static weight offsets, but only read these matrices when a
            # token uses them. Keep expert order for the rounded additions.
            moe = jax.lax.cond(active[e], lambda a: add_expert(a, e), lambda a: a, moe)
        else:
            moe = add_expert(moe, e)
    return moe


def run(x, seq_lens, k_cache, v_cache, input_norm, post_attention_norm,
        wq, bq, wk, bk, wv, bv, sinks, wo, bo, router_weight, router_bias,
        w_gate_up, b_gate_up, w_down, b_down):
    batch = x.shape[0]
    kv_heads, width = k_cache.shape[-2:]
    heads = wq.shape[1] // width
    a = rms(x, input_norm)
    q = (mm(a, wq) + bq).reshape(batch, heads, width)
    k = (mm(a, wk) + bk).reshape(batch, kv_heads, width)
    v = (mm(a, wv) + bv).reshape(batch, kv_heads, width)
    cos, sin = rope_tables(seq_lens)
    q = rotate(q, cos, sin).reshape(batch, kv_heads, heads // kv_heads, width)
    k = rotate(k, cos, sin)
    attn = attention(q, k, v, k_cache, v_cache, seq_lens, sinks)
    residual = x + (mm(attn.reshape(batch, -1), wo) + bo)
    z = rms(residual, post_attention_norm)
    selected, indices = jax.lax.top_k(mm(z, router_weight) + router_bias, 4)
    weights = jax.nn.softmax(selected.astype(F32), axis=-1).astype(BF16)
    moe = experts(z, indices, weights, w_gate_up, b_gate_up, w_down, b_down)
    return residual + moe, k, v

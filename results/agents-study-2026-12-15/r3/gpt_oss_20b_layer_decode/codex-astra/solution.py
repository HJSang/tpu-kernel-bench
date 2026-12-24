"""Single-token GPT-OSS decode with separate cache and current-token products."""

import math

import jax
import jax.numpy as jnp
import numpy as np


BF16 = jnp.bfloat16
F32 = jnp.float32


def _linear(x, w, b):
    return jnp.dot(x, w, preferred_element_type=F32).astype(BF16) + b


def _rms(x, weight):
    x = x.astype(F32)
    scale = jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + 1e-5)
    return (weight * (x * scale)).astype(BF16)


def _rope(q, k, positions):
    # Only the 32 inverse frequencies are static. Share one set of angles.
    def correction(rotations):
        return 32 * math.log(4096 / (2 * math.pi * rotations)) / math.log(150000)

    lo, hi = max(0., correction(32)), min(63., correction(1))
    j = np.arange(32, dtype=np.float32)
    ramp = np.clip((j - lo) / (hi - lo), 0., 1.)
    freq = 150000. ** (j / 32)
    inv = (1. - ramp) / freq + ramp / (32. * freq)
    angle = positions.astype(F32)[:, None, None] * jnp.asarray(inv, F32)
    factor = 1. + 0.1 * math.log(32.)
    cos = (factor * jnp.cos(angle)).astype(BF16)
    sin = (factor * jnp.sin(angle)).astype(BF16)

    def rotate(x):
        a, b = x[..., :32], x[..., 32:]
        return jnp.concatenate((a * cos - b * sin, b * cos + a * sin), axis=-1)

    return rotate(q), rotate(k)


def _attention(q, k, v, k_cache, v_cache, lengths, sinks):
    batch, capacity, heads, dim = k_cache.shape
    group = q.shape[1] // heads
    q = q.reshape(batch, heads, group, dim)
    sinks = sinks.reshape(1, heads, group)

    # Keep capacity aligned for both large contractions. The new token
    # participates in the same maximum and normalizer even for empty caches.
    scale = jnp.asarray(0.125, BF16)
    cached = jnp.einsum("bkgd,bckd->bkgc", q, k_cache, preferred_element_type=F32)
    visible = jnp.arange(capacity)[None, :] < lengths[:, None]
    scores = jnp.where(visible[:, None, None, :], cached.astype(BF16) * scale, -jnp.inf)
    current = jnp.einsum("bkgd,bkd->bkg", q, k, preferred_element_type=F32)
    new = current.astype(BF16) * scale

    peak = jnp.maximum(scores.max(axis=-1), jnp.maximum(sinks, new))
    # Subtract in bf16. The resulting maximum is already zero.
    ec = jnp.exp((scores - peak[..., None]).astype(F32))
    en = jnp.exp((new - peak).astype(F32))
    es = jnp.exp((sinks - peak).astype(F32))
    denom = ec.sum(axis=-1) + en + es
    probs = (ec / denom[..., None]).astype(BF16)
    p_new = (en / denom).astype(BF16)
    acc = jnp.einsum("bkgc,bckd->bkgd", probs, v_cache, preferred_element_type=F32)
    # Add the final product before rounding the attention output.
    acc = acc + p_new[..., None].astype(F32) * v[:, :, None, :].astype(F32)
    return acc.astype(BF16).reshape(batch, -1)


def _expert(z, wg, bg, wd, bd):
    gu = _linear(z, wg, bg)
    gate = jnp.minimum(gu[:, 0::2], 7.)
    up = jnp.clip(gu[:, 1::2], -7., 7.)
    scaled = (gate.astype(F32) * 1.702).astype(BF16)
    glu = gate * jax.nn.sigmoid(scaled.astype(F32)).astype(BF16)
    return _linear((up + 1.) * glu, wd, bd)


def _moe(z, logits, w_gate_up, b_gate_up, w_down, b_down):
    selected, indices = jax.lax.top_k(logits, 4)
    weights = jax.nn.softmax(selected.astype(F32), axis=-1).astype(BF16)
    num_experts = w_gate_up.shape[0]
    sparse = z.shape[0] <= 8
    if sparse:
        hit = indices[:, :, None] == jnp.arange(num_experts)
        active = jnp.any(hit, axis=(0, 1))
        routes = jnp.sum(jnp.where(hit, weights[:, :, None], 0.), axis=1)

    # Static indices let XLA fuse each weight slice into its dot. Accumulate
    # in expert order, including when several rows share a selected expert.
    moe = jnp.zeros_like(z)
    for e in range(num_experts):
        bg, bd = b_gate_up[e], b_down[e]
        if sparse:
            # Keep the small bias and route slices outside the branches.
            bg, bd, route = jax.lax.optimization_barrier((bg, bd, routes[:, e]))
        else:
            route = jnp.sum(jnp.where(indices == e, weights, 0.), axis=1)

        def add_expert(acc):
            out = _expert(z, w_gate_up[e], bg, w_down[e], bd)
            return acc + (out * route[:, None]).astype(BF16)

        if sparse:
            moe = jax.lax.cond(active[e], add_expert, lambda acc: acc, moe)
        else:
            moe = add_expert(moe)
    return moe


def run(x, seq_lens, k_cache, v_cache, input_norm, post_attention_norm,
        wq, bq, wk, bk, wv, bv, sinks, wo, bo, router_weight, router_bias,
        w_gate_up, b_gate_up, w_down, b_down):
    batch = x.shape[0]
    dim = k_cache.shape[-1]
    a = _rms(x, input_norm)
    q = _linear(a, wq, bq).reshape(batch, -1, dim)
    k = _linear(a, wk, bk).reshape(batch, -1, dim)
    v = _linear(a, wv, bv).reshape(batch, -1, dim)
    q, k = _rope(q, k, seq_lens)
    attn = _attention(q, k, v, k_cache, v_cache, seq_lens, sinks)
    residual = x + _linear(attn, wo, bo)
    z = _rms(residual, post_attention_norm)
    logits = _linear(z, router_weight, router_bias)
    moe = _moe(z, logits, w_gate_up, b_gate_up, w_down, b_down)
    return residual + moe, k, v

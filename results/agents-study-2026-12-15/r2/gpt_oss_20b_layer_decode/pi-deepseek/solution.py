"""gpt-oss full-attention decode layer.

Two changes against the plain-JAX baseline, both of which only remove memory traffic:

* attention: the baseline materialises ``concatenate([k_cache, k_new])`` (and the same for V) once per
  call, i.e. it copies the whole KV cache and reads it back.  The new token is instead handled by a
  second, tiny dot, the max / sum of the softmax are combined explicitly and the two partial PV
  products are added in float32.  Everything else (bf16 rounding, sink handling, masking) follows the
  baseline step for step.
* MoE: for a small batch there are fewer (token, expert) pairs than experts, so the loop over the 32
  experts wraps each expert in ``lax.cond`` on "does any token route to it"; the weights of an unused
  expert are then never fetched from HBM.  For a large batch every expert is used, so the plain
  unrolled loop (identical to the baseline) is kept.
"""
import math

import jax
import jax.numpy as jnp

EPS = 1e-5
F32 = jnp.float32
BF16 = jnp.bfloat16
NEG_INF = -float("inf")
EXPERTS = 32
TOP_K = 4


def mm(a, w):
    return jnp.dot(a.astype(BF16), w, preferred_element_type=F32).astype(BF16)


def rms(x, weight):
    xf = x.astype(F32)
    y = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return (weight * y).astype(BF16)


def yarn_inv_freq():
    j = jnp.arange(32, dtype=F32)
    correction = lambda rotations: 64 * math.log(4096 / (rotations * 2 * math.pi)) / (2 * math.log(150000))
    low, high = max(correction(32), 0.0), min(correction(1), 63.0)
    ramp = jnp.clip((j - low) / (high - low), 0.0, 1.0)
    pos_freqs = 150000.0 ** (2 * j / 64)
    return (1.0 - ramp) / pos_freqs + ramp / (32.0 * pos_freqs)


def rope(x, positions, inv, factor):
    angle = positions.astype(F32)[:, None] * inv[None, :]
    cos = (factor * jnp.cos(angle)).astype(BF16)[:, None, :]
    sin = (factor * jnp.sin(angle)).astype(BF16)[:, None, :]
    first, second = x[..., :32], x[..., 32:]
    return jnp.concatenate([first * cos - second * sin, second * cos + first * sin], axis=-1)


def expert_mm(z, w_gate_up, b_gate_up, w_down, b_down, e, route):
    gate_up = mm(z, w_gate_up[e]) + b_gate_up[e]
    gate, up = gate_up[:, 0::2], gate_up[:, 1::2]
    gate = jnp.minimum(gate, 7.0)
    up = jnp.clip(up, -7.0, 7.0)
    gated = (up + 1.0) * gate * jax.nn.sigmoid(gate * 1.702)
    out = mm(gated, w_down[e]) + b_down[e]
    return (out * route[:, None]).astype(BF16)


def run(x, seq_lens, k_cache, v_cache, input_norm, post_attention_norm,
        wq, bq, wk, bk, wv, bv, sinks, wo, bo, router_weight, router_bias,
        w_gate_up, b_gate_up, w_down, b_down):
    batch, hidden = x.shape
    capacity, kv_heads, head_dim = k_cache.shape[1:]
    q_heads = wq.shape[1] // head_dim
    group = q_heads // kv_heads

    inv = yarn_inv_freq()
    factor = 1.0 + 0.1 * math.log(32.0)

    a = rms(x, input_norm)
    q = (mm(a, wq) + bq).reshape(batch, q_heads, head_dim)
    k = (mm(a, wk) + bk).reshape(batch, kv_heads, head_dim)
    v = (mm(a, wv) + bv).reshape(batch, kv_heads, head_dim)
    q = rope(q, seq_lens, inv, factor)
    k = rope(k, seq_lens, inv, factor)

    # --- attention without concatenating the cache ------------------------------------------------
    qg = q.reshape(batch, kv_heads, group, head_dim)
    scale = jnp.asarray(0.125, BF16)
    s_cache = jnp.einsum("bkgd,bckd->bkgc", qg, k_cache, preferred_element_type=BF16) * scale
    s_new = jnp.einsum("bkgd,bkd->bkg", qg, k, preferred_element_type=BF16) * scale
    sink = sinks.astype(BF16).reshape(kv_heads, group)
    visible = jnp.arange(capacity)[None, :] < seq_lens[:, None]
    s_cache = jnp.where(visible[:, None, None, :], s_cache, NEG_INF)

    top = jnp.maximum(jnp.max(s_cache, axis=-1), jnp.maximum(s_new, sink[None]))
    e_cache = jnp.exp((s_cache - top[..., None]).astype(F32))
    e_new = jnp.exp((s_new - top).astype(F32))
    e_sink = jnp.exp((sink[None] - top).astype(F32))
    denom = jnp.sum(e_cache, axis=-1) + e_new + e_sink
    p_cache = (e_cache / denom[..., None]).astype(BF16)
    p_new = (e_new / denom).astype(BF16)

    attn = jnp.einsum("bkgc,bckd->bkgd", p_cache, v_cache, preferred_element_type=F32)
    attn = attn + jnp.einsum("bkg,bkd->bkgd", p_new, v, preferred_element_type=F32)
    attn = attn.astype(BF16).reshape(batch, q_heads * head_dim)

    projected = mm(attn, wo) + bo
    residual = x + projected
    z = rms(residual, post_attention_norm)

    logits = mm(z, router_weight) + router_bias
    selected, indices = jax.lax.top_k(logits, TOP_K)
    weights = jax.nn.softmax(selected.astype(F32), axis=-1).astype(BF16)

    if batch * TOP_K <= EXPERTS:
        # Fewer routed slots than experts: only fetch the experts that somebody uses.
        def take(moe, e):
            route = jnp.sum(jnp.where(indices == e, weights, 0.0), axis=1)
            return jax.lax.cond(jnp.any(indices == e),
                                lambda m: m + expert_mm(z, w_gate_up, b_gate_up, w_down, b_down, e, route),
                                lambda m: m, moe)
        moe = jnp.zeros_like(z)
        for e in range(EXPERTS):
            moe = take(moe, e)
    else:
        moe = jnp.zeros_like(z)
        for e in range(EXPERTS):
            route = jnp.sum(jnp.where(indices == e, weights, 0.0), axis=1)
            moe = moe + expert_mm(z, w_gate_up, b_gate_up, w_down, b_down, e, route)
    return residual + moe, k, v

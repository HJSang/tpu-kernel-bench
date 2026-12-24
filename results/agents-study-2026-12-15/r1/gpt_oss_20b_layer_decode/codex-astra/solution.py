"""Full-attention gpt-oss decode with batch-level expert skipping."""
import math
import jax
import jax.numpy as jnp

EPS = 1e-5
F32 = jnp.float32
BF16 = jnp.bfloat16


def mm(a, w):
    return jnp.dot(a.astype(BF16), w, preferred_element_type=F32).astype(BF16)


def rms(x, weight):
    xf = x.astype(F32)
    y = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return (weight * y).astype(BF16)


def rope(x, positions):
    j = jnp.arange(32, dtype=F32)
    correction = lambda rotations: 64 * math.log(4096 / (rotations * 2 * math.pi)) / (2 * math.log(150000))
    low, high = max(correction(32), 0.0), min(correction(1), 63.0)
    ramp = jnp.clip((j - low) / (high - low), 0.0, 1.0)
    pos_freqs = 150000.0 ** (2 * j / 64)
    inv = (1.0 - ramp) / pos_freqs + ramp / (32.0 * pos_freqs)
    angle = positions.astype(F32)[:, None] * inv[None, :]
    factor = 1.0 + 0.1 * math.log(32.0)
    cos = (factor * jnp.cos(angle)).astype(BF16)[:, None, :]
    sin = (factor * jnp.sin(angle)).astype(BF16)[:, None, :]
    first, second = x[..., :32], x[..., 32:]
    return jnp.concatenate([first * cos - second * sin, second * cos + first * sin], axis=-1)


def run(x, seq_lens, k_cache, v_cache, input_norm, post_attention_norm,
        wq, bq, wk, bk, wv, bv, sinks, wo, bo, router_weight, router_bias,
        w_gate_up, b_gate_up, w_down, b_down):
    batch, hidden = x.shape
    kv_heads, head_dim = k_cache.shape[-2:]
    q_heads = wq.shape[1] // head_dim
    group = q_heads // kv_heads
    a = rms(x, input_norm)
    q = (mm(a, wq) + bq).reshape(batch, q_heads, head_dim)
    k = (mm(a, wk) + bk).reshape(batch, kv_heads, head_dim)
    v = (mm(a, wv) + bv).reshape(batch, kv_heads, head_dim)
    q, k = rope(q, seq_lens), rope(k, seq_lens)

    keys = jnp.concatenate([k_cache, k[:, None]], axis=1)
    values = jnp.concatenate([v_cache, v[:, None]], axis=1)
    qg = q.reshape(batch, kv_heads, group, head_dim)
    scores = jnp.einsum("bkgd,bckd->bkgc", qg, keys, preferred_element_type=F32).astype(BF16)
    scores = scores * jnp.asarray(0.125, BF16)
    visible = jnp.concatenate([jnp.arange(k_cache.shape[1])[None, :] < seq_lens[:, None],
                               jnp.ones((batch, 1), bool)], axis=1)
    scores = jnp.where(visible[:, None, None, :], scores, -jnp.inf)
    scores = scores.reshape(batch, q_heads, -1)
    combined = jnp.concatenate([scores, jnp.broadcast_to(sinks[None, :, None], scores.shape[:2] + (1,)).astype(scores.dtype)], axis=-1)
    combined = combined - jnp.max(combined, axis=-1, keepdims=True)
    probs = jax.nn.softmax(combined.astype(F32), axis=-1).astype(BF16)[..., :-1]
    probs = probs.reshape(batch, kv_heads, group, -1)
    attn = jnp.einsum("bkgc,bckd->bkgd", probs, values, preferred_element_type=F32).astype(BF16)
    projected = mm(attn.reshape(batch, q_heads * head_dim), wo) + bo
    residual = x + projected
    z = rms(residual, post_attention_norm)

    logits = mm(z, router_weight) + router_bias
    selected, indices = jax.lax.top_k(logits, 4)
    weights = jax.nn.softmax(selected.astype(F32), axis=-1).astype(BF16)
    num_experts = w_gate_up.shape[0]
    sparse_batch = batch <= 8
    if sparse_batch:
        # Compute the dispatch table once for the batch. Multiple tokens
        # choosing the same expert share one pair of weight reads.
        dispatch = indices[:, :, None] == jnp.arange(num_experts)
        active = jnp.any(dispatch, axis=(0, 1))
        routes = jnp.sum(jnp.where(dispatch, weights[:, :, None], 0), axis=1)

    moe = jnp.zeros_like(z)
    for expert in range(num_experts):
        def add_expert(acc, e=expert):
            # Keep both static weight slices within the conditional.
            if sparse_batch:
                route = routes[:, e]
            else:
                route = jnp.sum(jnp.where(indices == e, weights, 0.0), axis=1)
            gate_up = mm(z, w_gate_up[e]) + b_gate_up[e]
            gate, up = gate_up[:, 0::2], gate_up[:, 1::2]
            gate = jnp.minimum(gate, 7.0)
            up = jnp.clip(up, -7.0, 7.0)
            gated = (up + 1.0) * gate * jax.nn.sigmoid(gate * 1.702)
            out = mm(gated, w_down[e]) + b_down[e]
            return acc + (out * route[:, None]).astype(BF16)

        # Preserve ascending expert order for bf16 accumulation. At batch
        # 64 almost every expert is used, so emit the plain dense graph.
        if sparse_batch:
            moe = jax.lax.cond(active[expert], add_expert, lambda acc: acc, moe)
        else:
            moe = add_expert(moe)
    return residual + moe, k, v

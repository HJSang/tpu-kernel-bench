"""gpt-oss full-attention decode layer: baseline XLA path, with unrouted experts skipped at small batch.

The MoE weights (1.6 GB of bf16) dominate the layer at decode: the dense baseline streams all 32 experts
through the MXU even though each token only routes to four.  With batch*4 picks over 32 experts the number
of distinct experts actually selected is about 32*(1-(7/8)**batch): ~21 at batch 8, 32 at batch 64.  So at
small batch every expert is wrapped in an on-device conditional that skips the weight stream when no token
routed to it (an unrouted expert contributes exactly zero in the dense formulation, so the numerics are
unchanged).  At large batch every expert is in use and the dense baseline path is kept as is.
"""
import math
import jax
import jax.numpy as jnp

EPS = 1e-5
F32 = jnp.float32
BF16 = jnp.bfloat16

# Skip-by-conditional only pays when a good share of the experts is expected to be unused.
SKIP_MAX_BATCH = 16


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


def expert_out(z, w_gu, b_gu, w_dn, b_dn):
    gate_up = mm(z, w_gu) + b_gu
    gate, up = gate_up[:, 0::2], gate_up[:, 1::2]
    gate = jnp.minimum(gate, 7.0)
    up = jnp.clip(up, -7.0, 7.0)
    gated = (up + 1.0) * gate * jax.nn.sigmoid(gate * 1.702)
    return mm(gated, w_dn) + b_dn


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
    n_experts = w_gate_up.shape[0]
    moe = jnp.zeros_like(z)

    if batch > SKIP_MAX_BATCH:
        # Every expert is in use: the dense baseline path.
        for expert in range(n_experts):
            route = jnp.sum(jnp.where(indices == expert, weights, 0.0), axis=1)
            out = expert_out(z, w_gate_up[expert], b_gate_up[expert], w_down[expert], b_down[expert])
            moe = moe + (out * route[:, None]).astype(BF16)
        return residual + moe, k, v

    # Route weight of every (expert, token); zero where the token did not pick the expert.
    onehot = indices[None, :, :] == jnp.arange(n_experts, dtype=indices.dtype)[:, None, None]
    routes = jnp.sum(jnp.where(onehot, weights[None], 0.0), axis=2)  # [experts, batch] bf16
    used = jnp.any(onehot, axis=(1, 2))  # [experts]
    for expert in range(n_experts):
        def routed(moe, expert=expert):
            out = expert_out(z, w_gate_up[expert], b_gate_up[expert], w_down[expert], b_down[expert])
            return moe + (out * routes[expert][:, None]).astype(BF16)

        moe = jax.lax.cond(used[expert], routed, lambda moe: moe, moe)
    return residual + moe, k, v

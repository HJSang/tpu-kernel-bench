"""Sparse routed-expert implementation of the gpt-oss decode layer."""
import math
import jax
import jax.numpy as jnp
from jax.experimental.pallas.ops.tpu.megablox.gmm import gmm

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


def sparse_moe(z, indices, weights, w_gate_up, b_gate_up, w_down, b_down):
    batch = z.shape[0]
    if jax.default_backend() != "tpu":
        moe = jnp.zeros_like(z)
        for expert in range(32):
            route = jnp.sum(jnp.where(indices == expert, weights, 0.0), axis=1)
            gate_up = mm(z, w_gate_up[expert]) + b_gate_up[expert]
            gate, up = gate_up[:, 0::2], gate_up[:, 1::2]
            gate = jnp.minimum(gate, 7.0)
            up = jnp.clip(up, -7.0, 7.0)
            gated = (up + 1.0) * gate * jax.nn.sigmoid(gate * 1.702)
            out = mm(gated, w_down[expert]) + b_down[expert]
            moe = moe + (out * route[:, None]).astype(BF16)
        return moe
    routes = batch * 4
    tile_m = 8 if routes < 32 else (128 if routes == 32 else 256)
    padded = (routes + tile_m - 1) // tile_m * tile_m
    flat_experts = indices.reshape(-1)
    order = jnp.argsort(flat_experts, stable=True)
    experts = flat_experts[order]
    token_ids = jnp.broadcast_to(jnp.arange(batch, dtype=jnp.int32)[:, None], (batch, 4)).reshape(-1)[order]
    route_weights = weights.reshape(-1)[order]
    sizes = jnp.bincount(flat_experts, length=32).astype(jnp.int32)
    if padded != routes:
        pad_expert = experts[-1]
        experts = jnp.concatenate([experts, jnp.full((padded - routes,), pad_expert, jnp.int32)])
        token_ids = jnp.concatenate([token_ids, jnp.zeros((padded - routes,), jnp.int32)])
        route_weights = jnp.concatenate([route_weights, jnp.zeros((padded - routes,), BF16)])
        sizes = sizes.at[pad_expert].add(padded - routes)
    sorted_z = z[token_ids]
    gate_up = gmm(sorted_z, w_gate_up, sizes, preferred_element_type=BF16, tiling=(tile_m, 128, 128))
    gate_up = gate_up + b_gate_up[experts]
    gate, up = gate_up[:, 0::2], gate_up[:, 1::2]
    gate = jnp.minimum(gate, 7.0)
    up = jnp.clip(up, -7.0, 7.0)
    gated = ((up + 1.0) * gate * jax.nn.sigmoid(gate * 1.702)).astype(BF16)
    out = gmm(gated, w_down, sizes, preferred_element_type=BF16, tiling=(tile_m, 128, 128))
    out = out + b_down[experts]
    weighted = (out * route_weights[:, None]).astype(BF16)
    moe = jnp.zeros_like(z).at[token_ids].add(weighted)
    return moe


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

    qg = q.reshape(batch, kv_heads, group, head_dim)
    scores = jnp.einsum("bkgd,bckd->bkgc", qg, k_cache, preferred_element_type=F32).astype(BF16)
    scores = scores * jnp.asarray(0.125, BF16)
    visible = jnp.arange(k_cache.shape[1])[None, :] < seq_lens[:, None]
    scores = jnp.where(visible[:, None, None, :], scores, -jnp.inf)
    new_scores = jnp.einsum("bkgd,bkd->bkg", qg, k, preferred_element_type=F32).astype(BF16)
    new_scores = new_scores * jnp.asarray(0.125, BF16)
    new_scores = new_scores.reshape(batch, q_heads)
    scores = scores.reshape(batch, q_heads, -1)
    maximum = jnp.maximum(jnp.max(scores, axis=-1), new_scores)
    maximum = jnp.maximum(maximum, sinks[None, :].astype(BF16))
    exp_scores = jnp.exp(scores.astype(F32) - maximum[..., None])
    exp_new = jnp.exp(new_scores.astype(F32) - maximum)
    exp_sink = jnp.exp(sinks[None, :].astype(F32) - maximum)
    denom = jnp.sum(exp_scores, axis=-1) + exp_new + exp_sink
    probs = (exp_scores / denom[..., None]).astype(BF16).reshape(batch, kv_heads, group, -1)
    probs_new = (exp_new / denom).astype(BF16).reshape(batch, kv_heads, group)
    attn = jnp.einsum("bkgc,bckd->bkgd", probs, v_cache, preferred_element_type=F32).astype(BF16)
    attn = attn + probs_new[..., None].astype(BF16) * v[:, :, None, :]
    projected = mm(attn.reshape(batch, q_heads * head_dim), wo) + bo
    residual = x + projected
    z = rms(residual, post_attention_norm)

    logits = mm(z, router_weight) + router_bias
    selected, indices = jax.lax.top_k(logits, 4)
    weights = jax.nn.softmax(selected.astype(F32), axis=-1).astype(BF16)
    moe = sparse_moe(z, indices, weights, w_gate_up, b_gate_up, w_down, b_down)
    return residual + moe, k, v

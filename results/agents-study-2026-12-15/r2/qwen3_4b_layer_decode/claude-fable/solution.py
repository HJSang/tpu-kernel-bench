"""Qwen3-4B decoder layer (decode step): plain JAX/XLA, with the KV cache read in place.

The baseline concatenates the new token onto both caches, which materialises a second copy of each
cache before the attention matmuls. Here the caches are only ever read by the two attention matmuls;
the new token's score and value are folded into the softmax and the value sum analytically.
"""
import jax
import jax.numpy as jnp

EPS = 1e-6
THETA = 1000000.0
F32 = jnp.float32
BF16 = jnp.bfloat16


def mm(x, w):
    return jnp.dot(x.astype(BF16), w, preferred_element_type=F32).astype(BF16)


def rms_norm(x, weight):
    xf = x.astype(F32)
    normed = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return weight * normed.astype(BF16)


def rope(x, positions):
    dim = x.shape[-1]
    j = jnp.arange(0, dim, 2, dtype=F32)
    freq = 1.0 / (THETA ** (j / dim))
    angle = positions.astype(F32)[..., None] * freq[None, None, :]
    angle = jnp.concatenate([angle, angle], axis=-1)
    cos = jnp.cos(angle).astype(BF16)[:, :, None, :]
    sin = jnp.sin(angle).astype(BF16)[:, :, None, :]
    half = dim // 2
    rotated = jnp.concatenate([-x[..., half:], x[..., :half]], axis=-1)
    return (x * cos).astype(BF16) + (rotated * sin).astype(BF16)


def run(x, seq_lens, k_cache, v_cache, attn_norm, ffn_norm, q_norm, k_norm,
        wq, wk, wv, wo, w_gate, w_up, w_down):
    batch, capacity, kv_heads, dim = k_cache.shape
    q_heads = wq.shape[1] // dim
    group = q_heads // kv_heads
    scale = dim ** -0.5
    positions = seq_lens[:, None]

    a = rms_norm(x, attn_norm)
    q = mm(a, wq).reshape(batch, 1, q_heads, dim)
    k = mm(a, wk).reshape(batch, 1, kv_heads, dim)
    v = mm(a, wv).reshape(batch, kv_heads, dim)
    q = rope(rms_norm(q, q_norm), positions)[:, 0]
    k = rope(rms_norm(k, k_norm), positions)[:, 0]
    qg = q.reshape(batch, kv_heads, group, dim)

    # Scores against the cache (read in place) and against the new token.
    s_c = jnp.einsum("bkgd,bckd->bkgc", qg, k_cache, preferred_element_type=F32)
    s_c = (s_c.astype(BF16) * scale).astype(BF16)
    s_n = jnp.einsum("bkgd,bkd->bkg", qg, k, preferred_element_type=F32)
    s_n = (s_n.astype(BF16) * scale).astype(BF16).astype(F32)[..., None]      # [B, K, G, 1]

    # float32 softmax over {visible cache slots, new token}; results rounded to bf16.
    visible = (jnp.arange(capacity, dtype=jnp.int32)[None, :] < seq_lens[:, None])[:, None, None, :]
    s_c = jnp.where(visible, s_c.astype(F32), -jnp.inf)
    m = jnp.maximum(jnp.max(s_c, axis=-1, keepdims=True), s_n)
    e_c = jnp.exp(s_c - m)
    e_n = jnp.exp(s_n - m)
    inv_l = 1.0 / (jnp.sum(e_c, axis=-1, keepdims=True) + e_n)
    p_c = (e_c * inv_l).astype(BF16)                                           # [B, K, G, C]
    p_n = (e_n * inv_l).astype(BF16)                                           # [B, K, G, 1]

    # Value sum over the cache: contract the slot axis with the cache in its stored order, for all
    # (query head, kv head) pairs, then keep each query head's own kv head.
    w = jnp.einsum("bhc,bckd->bhkd", p_c.reshape(batch, q_heads, capacity), v_cache,
                   preferred_element_type=F32)                                 # [B, Hq, K, D]
    w = w.reshape(batch, kv_heads, group, kv_heads, dim)
    own = jnp.eye(kv_heads, dtype=bool)[None, :, None, :, None]
    acc = jnp.sum(jnp.where(own, w, 0.0), axis=3)                              # [B, K, G, D]
    acc = acc + p_n.astype(F32) * v.astype(F32)[:, :, None, :]
    attn = acc.astype(BF16).reshape(batch, q_heads * dim)

    h = x + mm(attn, wo)
    f = rms_norm(h, ffn_norm)
    mlp = mm(jax.nn.silu(mm(f, w_gate)) * mm(f, w_up), w_down)
    return h + mlp, k, v

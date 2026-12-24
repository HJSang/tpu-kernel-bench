"""Qwen3-4B decoder layer, decode: plain JAX with a blockwise (flash) attention over the KV cache.

The KV cache is never copied or concatenated: attention reads it in place, block by block, keeping the
softmax state (running max, running sum, unnormalised output) in float32 accumulators. The new token is
folded in at the end, so the whole thing is a handful of matmuls plus one loop over KV blocks.
"""
import jax
import jax.numpy as jnp
from jax import lax

EPS = 1e-6
THETA = 1000000.0
F32 = jnp.float32
BF16 = jnp.bfloat16
MASK = -1e30  # finite: an all-masked row must not produce inf - inf


def mm(x, w):
    return jnp.dot(x.astype(BF16), w, preferred_element_type=F32).astype(BF16)


def rms_norm(x, weight):
    xf = x.astype(F32)
    normed = xf * lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return weight * normed.astype(BF16)


def _rope_tables(positions, dim):
    j = jnp.arange(0, dim, 2, dtype=F32)
    freq = 1.0 / (THETA ** (j / dim))
    angle = positions.astype(F32)[:, None] * freq[None, :]
    angle = jnp.concatenate([angle, angle], axis=-1)
    return jnp.cos(angle).astype(BF16)[:, None, :], jnp.sin(angle).astype(BF16)[:, None, :]


def rope(x, cos, sin):
    half = x.shape[-1] // 2
    rotated = jnp.concatenate([-x[..., half:], x[..., :half]], axis=-1)
    return (x * cos).astype(BF16) + (rotated * sin).astype(BF16)


def _scaled(scores, scale):
    return (scores.astype(BF16) * scale).astype(BF16)


def _attention(q, k_new, v_new, k_cache, v_cache, seq_lens, scale):
    """q [B, KH, G, D]; caches [B, C, KH, D]; returns attention output [B, KH, G, D] bf16."""
    batch, capacity, kv_heads, dim = k_cache.shape
    group = q.shape[2]
    block = 512
    while capacity % block:
        block //= 2
    probe = jnp.arange(block, dtype=jnp.int32)[None, :]

    m = jnp.full((batch, kv_heads, group, 1), -jnp.inf, F32)
    l = jnp.zeros((batch, kv_heads, group, 1), F32)
    acc = jnp.zeros((batch, kv_heads, group, dim), F32)
    for start in range(0, capacity, block):
        visible = (start + probe) < seq_lens[:, None]
        s = jnp.einsum("bkgd,bckd->bkgc", q, k_cache[:, start:start + block],
                       preferred_element_type=F32)
        s = jnp.where(visible[:, None, None, :], _scaled(s, scale),
                      jnp.array(MASK, BF16)).astype(F32)
        m_blk = s.max(axis=-1, keepdims=True)
        m_new = jnp.maximum(m, m_blk)
        alpha = jnp.exp(m - m_new)
        e = jnp.exp(s - m_new)
        l = l * alpha + e.sum(axis=-1, keepdims=True)
        part = jnp.einsum("bkgc,bckd->bkgd", e.astype(BF16),
                          v_cache[:, start:start + block], preferred_element_type=F32)
        acc = acc * alpha + part
        m = m_new

    s_new = _scaled(jnp.einsum("bkgd,bkd->bkg", q, k_new, preferred_element_type=F32),
                    scale).astype(F32)[..., None]
    m_all = jnp.maximum(m, s_new)
    w = jnp.exp(m - m_all)
    w_new = jnp.exp(s_new - m_all)
    l_all = l * w + w_new
    acc = acc * w + w_new * v_new[:, :, None, :].astype(F32)
    return (acc / l_all).astype(BF16)


def run(x, seq_lens, k_cache, v_cache, attn_norm, ffn_norm, q_norm, k_norm,
        wq, wk, wv, wo, w_gate, w_up, w_down):
    batch, capacity, kv_heads, dim = k_cache.shape
    q_heads = wq.shape[1] // dim
    group = q_heads // kv_heads
    scale = dim ** -0.5

    a = rms_norm(x, attn_norm)
    q = mm(a, wq).reshape(batch, q_heads, dim)
    k = mm(a, wk).reshape(batch, kv_heads, dim)
    v = mm(a, wv).reshape(batch, kv_heads, dim)

    cos, sin = _rope_tables(seq_lens, dim)
    q = rope(rms_norm(q, q_norm), cos, sin).reshape(batch, kv_heads, group, dim)
    k = rope(rms_norm(k, k_norm), cos, sin)

    attn = _attention(q, k, v, k_cache, v_cache, seq_lens, scale)
    attn = attn.reshape(batch, q_heads * dim)

    h = x + mm(attn, wo)
    f = rms_norm(h, ffn_norm)
    mlp = mm(jax.nn.silu(mm(f, w_gate)) * mm(f, w_up), w_down)
    return h + mlp, k, v

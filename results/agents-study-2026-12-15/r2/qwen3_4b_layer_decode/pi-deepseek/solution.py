"""Qwen3-4B decoder layer at decode: fused flash-style attention over the KV cache.

Math is the HF contract in the task README (see baseline.py); the differences from the plain-JAX
baseline are purely about memory traffic:
  * the KV cache is never concatenated with the new token (the baseline copies both full caches),
  * attention is one online-softmax pass over cache blocks that keeps scores in registers instead of
    writing a [B, H, capacity] score matrix and a probability matrix to HBM.
The per-element arithmetic and its bf16 rounding points match the baseline exactly.
"""
import jax
import jax.numpy as jnp
from jax import lax

EPS = 1e-6
THETA = 1000000.0
F32 = jnp.float32
BF16 = jnp.bfloat16
NEG_INF = -jnp.inf


def mm(x, w):
    return jnp.dot(x.astype(BF16), w, preferred_element_type=F32).astype(BF16)


def rms_norm(x, weight):
    xf = x.astype(F32)
    normed = xf * lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return weight * normed.astype(BF16)


def rope_tables(positions, dim):
    j = jnp.arange(0, dim, 2, dtype=F32)
    freq = 1.0 / (THETA ** (j / dim))
    angle = positions.astype(F32)[..., None] * freq[None, None, :]
    angle = jnp.concatenate([angle, angle], axis=-1)
    cos = jnp.cos(angle).astype(BF16)[:, :, None, :]
    sin = jnp.sin(angle).astype(BF16)[:, :, None, :]
    return cos, sin


def rope(x, cos, sin):
    dim = x.shape[-1]
    half = dim // 2
    rotated = jnp.concatenate([-x[..., half:], x[..., :half]], axis=-1)
    return (x * cos).astype(BF16) + (rotated * sin).astype(BF16)


def block_size(capacity):
    """Largest power-of-two block (<= 512) that divides the cache capacity."""
    blk = 1
    while blk * 2 <= capacity and blk < 512:
        blk *= 2
    while capacity % blk:
        blk //= 2
    return blk


def attention(qg, k, v, k_cache, v_cache, seq_lens):
    """Online-softmax (flash) decoding attention over the used part of the cache.

    qg: [B, KV, G, D] bf16, k/v: [B, KV, D] bf16 (new token), caches: [B, capacity, KV, D] bf16.
    """
    batch, kv_heads, group, dim = qg.shape
    capacity = k_cache.shape[1]
    scale = dim ** -0.5
    blk = block_size(capacity)

    # The new token is the first element of the online softmax: its key is always visible.
    s0 = jnp.einsum("bkgd,bkd->bkg", qg, k, preferred_element_type=F32)
    s0 = (s0.astype(BF16) * scale).astype(BF16).astype(F32)
    m = s0
    l = jnp.ones_like(s0)
    acc = jnp.broadcast_to(v[:, :, None, :], (batch, kv_heads, group, dim)).astype(F32)

    slots = jnp.arange(blk)
    for i0 in range(0, capacity, blk):
        kb = k_cache[:, i0:i0 + blk]                       # [B, blk, KV, D]
        vb = v_cache[:, i0:i0 + blk]
        s = jnp.einsum("bkgd,bckd->bkgc", qg, kb, preferred_element_type=F32)
        s = (s.astype(BF16) * scale).astype(BF16)
        visible = (i0 + slots)[None, :] < seq_lens[:, None]  # [B, blk]
        s = jnp.where(visible[:, None, None, :], s, NEG_INF).astype(F32)
        m_new = jnp.maximum(m, jnp.max(s, axis=-1))
        corr = jnp.exp(m - m_new)
        p = jnp.exp(s - m_new[..., None])
        l = l * corr + jnp.sum(p, axis=-1)
        acc = acc * corr[..., None] + jnp.einsum(
            "bkgc,bckd->bkgd", p.astype(BF16), vb, preferred_element_type=F32)
        m = m_new

    return (acc / l[..., None]).astype(BF16)


def run(x, seq_lens, k_cache, v_cache, attn_norm, ffn_norm, q_norm, k_norm,
        wq, wk, wv, wo, w_gate, w_up, w_down):
    batch, capacity, kv_heads, dim = k_cache.shape
    q_heads = wq.shape[1] // dim
    group = q_heads // kv_heads
    positions = seq_lens[:, None]
    cos, sin = rope_tables(positions, dim)

    a = rms_norm(x, attn_norm)
    q = mm(a, wq).reshape(batch, 1, q_heads, dim)
    k = mm(a, wk).reshape(batch, 1, kv_heads, dim)
    v = mm(a, wv).reshape(batch, kv_heads, dim)
    q = rope(rms_norm(q, q_norm), cos, sin)[:, 0]
    k = rope(rms_norm(k, k_norm), cos, sin)[:, 0]

    qg = q.reshape(batch, kv_heads, group, dim)
    attn = attention(qg, k, v, k_cache, v_cache, seq_lens)

    h = x + mm(attn.reshape(batch, q_heads * dim), wo)
    f = rms_norm(h, ffn_norm)
    mlp = mm(jax.nn.silu(mm(f, w_gate)) * mm(f, w_up), w_down)
    return h + mlp, k, v

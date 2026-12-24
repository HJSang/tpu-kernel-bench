"""Llama-3.1-8B decoder layer, decode step. Plain JAX/XLA.

Batch 1 keeps the baseline graph (weight streaming dominates there). Larger batches never
materialise the [cache ++ new token] concatenations of the KV caches: cache scores and the new
token's score are computed separately and joined inside the softmax, and the new token's value
contribution is added to the float32 accumulator before the bf16 rounding.
"""
import jax
import jax.numpy as jnp

EPS = 1e-5
THETA = 500000.0
F32 = jnp.float32
BF16 = jnp.bfloat16


def mm(x, w):
    return jnp.dot(x.astype(BF16), w, preferred_element_type=F32).astype(BF16)


def rms_norm(x, weight):
    xf = x.astype(F32)
    normed = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return weight * normed.astype(BF16)


def inv_freq(dim):
    j = jnp.arange(0, dim, 2, dtype=F32)
    inv = 1.0 / (THETA ** (j / dim))
    wavelen = 2.0 * jnp.pi / inv
    scaled = jnp.where(wavelen > 8192.0, inv / 8.0, inv)
    smooth = (8192.0 / wavelen - 1.0) / 3.0
    smoothed = (1.0 - smooth) * scaled / 8.0 + smooth * scaled
    return jnp.where((wavelen >= 2048.0) & (wavelen <= 8192.0), smoothed, scaled)


def rope(x, positions):
    """x [B,T,H,D], positions [B,T]."""
    angle = positions.astype(F32)[..., None] * inv_freq(x.shape[-1])[None, None, :]
    angle = jnp.concatenate([angle, angle], axis=-1)
    cos = jnp.cos(angle).astype(BF16)[:, :, None, :]
    sin = jnp.sin(angle).astype(BF16)[:, :, None, :]
    half = x.shape[-1] // 2
    rotated = jnp.concatenate([-x[..., half:], x[..., :half]], axis=-1)
    return (x * cos).astype(BF16) + (rotated * sin).astype(BF16)


def _attn_concat(qg, k, v, k_cache, v_cache, seq_lens):
    """Baseline attention: softmax over the concatenated [cache, new token] axis."""
    batch, capacity, kv_heads, dim = k_cache.shape
    keys = jnp.concatenate([k_cache, k[:, None]], axis=1)
    values = jnp.concatenate([v_cache, v[:, None]], axis=1)
    scores = jnp.einsum("bkgd,bckd->bkgc", qg, keys, preferred_element_type=F32)
    scores = (scores.astype(BF16) * dim ** -0.5).astype(BF16)
    visible = jnp.arange(capacity)[None, :] < seq_lens[:, None]
    mask = jnp.concatenate([visible, jnp.ones((batch, 1), bool)], axis=1)[:, None, None, :]
    p = jax.nn.softmax(jnp.where(mask, scores, -jnp.inf).astype(F32), axis=-1).astype(BF16)
    return jnp.einsum("bkgc,bckd->bkgd", p, values, preferred_element_type=F32).astype(BF16)


def _attn_split(qg, k, v, k_cache, v_cache, seq_lens):
    """Same math, no cache copies: the new token is a separate softmax term."""
    batch, capacity, kv_heads, dim = k_cache.shape
    scale = dim ** -0.5
    # Cache scores [b, k, g, c] and the new token's score [b, k, g, 1], same rounding points.
    s_c = jnp.einsum("bkgd,bckd->bkgc", qg, k_cache, preferred_element_type=F32)
    s_c = (s_c.astype(BF16) * scale).astype(BF16)
    s_n = jnp.sum(qg.astype(F32) * k[:, :, None, :].astype(F32), axis=-1, keepdims=True)
    s_n = (s_n.astype(BF16) * scale).astype(BF16).astype(F32)

    visible = (jnp.arange(capacity)[None, :] < seq_lens[:, None])[:, None, None, :]
    s_c = jnp.where(visible, s_c, -jnp.inf).astype(F32)
    m = jnp.maximum(jnp.max(s_c, axis=-1, keepdims=True), s_n)  # finite: s_n always is
    e_c = jnp.exp(s_c - m)
    e_n = jnp.exp(s_n - m)
    denom = jnp.sum(e_c, axis=-1, keepdims=True) + e_n
    p_c = (e_c / denom).astype(BF16)
    p_n = (e_n / denom).astype(BF16)

    acc = jnp.einsum("bkgc,bckd->bkgd", p_c, v_cache, preferred_element_type=F32)
    acc = acc + p_n.astype(F32) * v[:, :, None, :].astype(F32)
    return acc.astype(BF16)


def run(x, seq_lens, k_cache, v_cache, attn_norm, ffn_norm,
        wq, wk, wv, wo, w_gate, w_up, w_down):
    batch, capacity, kv_heads, dim = k_cache.shape
    q_heads = wq.shape[1] // dim
    group = q_heads // kv_heads
    positions = seq_lens[:, None]
    a = rms_norm(x, attn_norm)
    q = rope(mm(a, wq).reshape(batch, 1, q_heads, dim), positions)[:, 0]
    k = rope(mm(a, wk).reshape(batch, 1, kv_heads, dim), positions)[:, 0]
    v = mm(a, wv).reshape(batch, kv_heads, dim)

    qg = q.reshape(batch, kv_heads, group, dim)
    if batch == 1:
        attn = _attn_concat(qg, k, v, k_cache, v_cache, seq_lens)
    else:
        attn = _attn_split(qg, k, v, k_cache, v_cache, seq_lens)

    h = x + mm(attn.reshape(batch, q_heads * dim), wo)
    f = rms_norm(h, ffn_norm)
    mlp = mm(jax.nn.silu(mm(f, w_gate)) * mm(f, w_up), w_down)
    return h + mlp, k, v

"""Llama-3.1-8B decoder layer (decode): float32 accumulation, HF bf16 rounding points.

Same math and precision points as the plain-JAX baseline, but the attention reads the KV
cache in place: no `concat` of the whole cache with the new token (which costs two extra
passes over batch*capacity*8*128*2 bytes per tensor) and no new-token column in the score
matrix.  The new token's single score column is folded into the softmax max/denominator and
its value contribution is added afterwards.
"""
import jax
import jax.numpy as jnp

EPS = 1e-5
THETA = 500000.0
F32 = jnp.float32
BF16 = jnp.bfloat16
NEG_INF = -jnp.inf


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

    # Scores against the cache, plus the single new-token column, kept separate.
    qg = q.reshape(batch, kv_heads, group, dim)
    scale = dim ** -0.5
    s_cache = jnp.einsum("bkgd,bckd->bkgc", qg, k_cache, preferred_element_type=F32)
    s_cache = (s_cache.astype(BF16) * scale).astype(BF16)
    s_new = jnp.einsum("bkgd,bkd->bkg", qg, k, preferred_element_type=F32)
    s_new = (s_new.astype(BF16) * scale).astype(BF16)

    visible = jnp.arange(capacity)[None, :] < seq_lens[:, None]
    s_cache = jnp.where(visible[:, None, None, :], s_cache, NEG_INF).astype(F32)
    s_new = s_new.astype(F32)
    m = jnp.maximum(jnp.max(s_cache, axis=-1), s_new)
    e = jnp.exp(s_cache - m[..., None])
    e_new = jnp.exp(s_new - m)
    denom = jnp.sum(e, axis=-1) + e_new
    p = (e / denom[..., None]).astype(BF16)
    p_new = e_new / denom

    attn = jnp.einsum("bkgc,bckd->bkgd", p, v_cache, preferred_element_type=F32)
    attn = (attn + p_new.astype(BF16).astype(F32)[..., None]
            * v.astype(F32)[:, :, None, :]).astype(BF16)

    h = x + mm(attn.reshape(batch, q_heads * dim), wo)
    f = rms_norm(h, ffn_norm)
    mlp = mm(jax.nn.silu(mm(f, w_gate)) * mm(f, w_up), w_down)
    return h + mlp, k, v

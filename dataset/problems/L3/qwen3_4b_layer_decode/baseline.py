"""Plain JAX Qwen3-4B decoder layer: pre-RoPE Q/K norms and HF bf16 rounding points."""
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
    positions = seq_lens[:, None]
    a = rms_norm(x, attn_norm)
    q = mm(a, wq).reshape(batch, 1, q_heads, dim)
    k = mm(a, wk).reshape(batch, 1, kv_heads, dim)
    v = mm(a, wv).reshape(batch, kv_heads, dim)
    q = rope(rms_norm(q, q_norm), positions)[:, 0]
    k = rope(rms_norm(k, k_norm), positions)[:, 0]

    keys = jnp.concatenate([k_cache, k[:, None]], axis=1)
    values = jnp.concatenate([v_cache, v[:, None]], axis=1)
    qg = q.reshape(batch, kv_heads, group, dim)
    scores = jnp.einsum("bkgd,bckd->bkgc", qg, keys, preferred_element_type=F32)
    scores = (scores.astype(BF16) * dim ** -0.5).astype(BF16)
    visible = jnp.arange(capacity)[None, :] < seq_lens[:, None]
    mask = jnp.concatenate([visible, jnp.ones((batch, 1), bool)], axis=1)[:, None, None, :]
    p = jax.nn.softmax(jnp.where(mask, scores, -jnp.inf).astype(F32), axis=-1).astype(BF16)
    attn = jnp.einsum("bkgc,bckd->bkgd", p, values, preferred_element_type=F32).astype(BF16)

    h = x + mm(attn.reshape(batch, q_heads * dim), wo)
    f = rms_norm(h, ffn_norm)
    mlp = mm(jax.nn.silu(mm(f, w_gate)) * mm(f, w_up), w_down)
    return h + mlp, k, v

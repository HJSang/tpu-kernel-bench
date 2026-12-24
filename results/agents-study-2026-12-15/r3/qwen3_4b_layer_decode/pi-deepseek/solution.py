"""Qwen3-4B decoder layer at decode, without materialising the grown KV cache.

The baseline concatenates the new token onto the whole KV cache, which copies `capacity` slots per
request (~0.5-1 GB for the timed workloads).  Here the new token is handled as one extra row of the
score matrix, so the caches are only ever read.
"""
import jax
import jax.numpy as jnp

BF16 = jnp.bfloat16
F32 = jnp.float32
EPS = 1e-6
THETA = 1000000.0


def _rms(x, w):
    xf = x.astype(F32)
    inv = jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return w * (xf * inv).astype(BF16)


def _mm(x, w):
    return jnp.dot(x, w, preferred_element_type=F32).astype(BF16)


def _rope(x, c, s):
    """Full rotate-half RoPE, c/s the duplicated-half cos/sin of the first half (bf16)."""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    o1 = x1 * c - x2 * s
    o2 = x2 * c + x1 * s
    return jnp.concatenate([o1, o2], axis=-1).astype(BF16)


def run(x, seq_lens, k_cache, v_cache, attn_norm, ffn_norm, q_norm, k_norm,
        wq, wk, wv, wo, w_gate, w_up, w_down):
    batch, capacity, kv_heads, dim = k_cache.shape
    q_heads = wq.shape[1] // dim
    group = q_heads // kv_heads

    j = jnp.arange(0, dim // 2, dtype=F32) * 2.0
    freq = 1.0 / (THETA ** (j / dim))
    ang = seq_lens.astype(F32)[:, None] * freq[None, :]
    c = jnp.cos(ang).astype(BF16)[:, None, :]
    s = jnp.sin(ang).astype(BF16)[:, None, :]

    a = _rms(x, attn_norm)
    q = _rope(_rms(_mm(a, wq).reshape(batch, q_heads, dim), q_norm), c, s)
    k = _rope(_rms(_mm(a, wk).reshape(batch, kv_heads, dim), k_norm), c, s)
    v = _mm(a, wv).reshape(batch, kv_heads, dim)

    qg = q.reshape(batch, kv_heads, group, dim)
    scale = dim ** -0.5
    # K @ q^T: the contract dim is already the minor dim of the cache, so no cache transpose is needed.
    sc = jnp.einsum("bckd,bkgd->bkcg", k_cache, qg, preferred_element_type=F32)
    sn = jnp.einsum("bkgd,bkd->bkg", qg, k, preferred_element_type=F32)
    sc = jnp.transpose((sc.astype(BF16) * scale).astype(F32), (0, 1, 3, 2))  # (b,kv,g,cap)
    sn = (sn.astype(BF16) * scale).astype(F32)[:, :, :, None]

    vis = jnp.arange(capacity)[None, None, None, :] < seq_lens[:, None, None, None]
    sc = jnp.where(vis, sc, -jnp.inf)
    p = jax.nn.softmax(jnp.concatenate([sc, sn], axis=-1), axis=-1)
    pc = p[..., :capacity].astype(BF16)
    pn = p[..., capacity:]

    attn = jnp.einsum("bkgc,bckd->bkgd", pc, v_cache, preferred_element_type=F32)
    attn = attn + pn * v.astype(F32)[:, :, None, :]
    attn = attn.astype(BF16).reshape(batch, q_heads * dim)

    h = x + _mm(attn, wo)
    f = _rms(h, ffn_norm)
    act = jax.nn.silu(_mm(f, w_gate)) * _mm(f, w_up)
    mlp = _mm(act.astype(BF16), w_down)
    return (h + mlp).astype(BF16), k, v

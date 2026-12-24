"""Plain JAX: the layer loop is unrolled, so XLA sees the whole step as one program."""
import jax
import jax.numpy as jnp

EPS = 1e-5
ROPE_THETA = 500000.0
F32 = jnp.float32
BF16 = jnp.bfloat16


def rms_norm(x, weight):
    return x * jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + EPS) * weight


def rope(x, positions):
    half = x.shape[-1] // 2
    inv_freq = ROPE_THETA ** (-jnp.arange(half, dtype=F32) * 2.0 / x.shape[-1])
    angle = positions[:, None, None].astype(F32) * inv_freq[None, None, :]
    cos, sin = jnp.cos(angle), jnp.sin(angle)
    x1, x2 = x[..., :half], x[..., half:]
    return jnp.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)


def mm(a, w):
    return jnp.dot(a.astype(BF16), w, preferred_element_type=F32)


def run(x, seq_lens, k_cache, v_cache, attn_norm, ffn_norm, final_norm,
        wq, wk, wv, wo, w_gate, w_up, w_down):
    layers, batch, capacity, kv_heads, head_dim = k_cache.shape
    q_heads = wq.shape[2] // head_dim
    group = q_heads // kv_heads
    # Cached positions < seq_len are visible; the new token goes in an extra last slot.
    visible = jnp.arange(capacity)[None, :] < seq_lens[:, None]                    # [B, C]
    h = x.astype(F32)
    new_k, new_v = [], []
    for l in range(layers):
        a = rms_norm(h, attn_norm[l])
        q = rope(mm(a, wq[l]).reshape(batch, q_heads, head_dim), seq_lens)
        k = rope(mm(a, wk[l]).reshape(batch, kv_heads, head_dim), seq_lens).astype(BF16)
        v = mm(a, wv[l]).reshape(batch, kv_heads, head_dim).astype(BF16)
        new_k.append(k)
        new_v.append(v)

        keys = jnp.concatenate([k_cache[l], k[:, None]], axis=1)                    # [B, C+1, KVH, D]
        values = jnp.concatenate([v_cache[l], v[:, None]], axis=1)
        qg = q.astype(BF16).reshape(batch, kv_heads, group, head_dim)
        scores = jnp.einsum("bkgd,bckd->bkgc", qg, keys, preferred_element_type=F32) * head_dim ** -0.5
        mask = jnp.concatenate([visible, jnp.ones((batch, 1), bool)], axis=1)[:, None, None, :]
        p = jax.nn.softmax(jnp.where(mask, scores, -jnp.inf), axis=-1)
        attn = jnp.einsum("bkgc,bckd->bkgd", p.astype(BF16), values, preferred_element_type=F32)
        h = h + mm(attn.reshape(batch, q_heads * head_dim), wo[l])

        f = rms_norm(h, ffn_norm[l])
        h = h + mm(jax.nn.silu(mm(f, w_gate[l])) * mm(f, w_up[l]), w_down[l])

    return rms_norm(h, final_norm), jnp.stack(new_k), jnp.stack(new_v)

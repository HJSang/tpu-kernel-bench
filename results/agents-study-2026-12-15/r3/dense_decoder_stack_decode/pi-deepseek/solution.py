"""One decode token through the whole dense decoder stack (plain JAX, unrolled layers).

Same math, same bf16 rounding points and the same fused-program structure as baseline.py. The one
change is attention: instead of building `concatenate([k_cache[l], new_k])` (a [B, C+1, KVH, D] bf16
copy of the cache, which XLA materialises and then re-reads: ~4*B*C*KVH*D bytes of HBM traffic per
layer, i.e. more than the whole weight stream at batch 8 / 8k context), the cached positions are
scored directly out of `k_cache[l]` / `v_cache[l]` and the single new-token column is added as a
separate rank-1 term. The softmax still runs over the C+1 columns (cached + new), so the result is
the same up to accumulation order.
"""
import jax
import jax.numpy as jnp

EPS = 1e-5
ROPE_THETA = 500000.0
F32 = jnp.float32
BF16 = jnp.bfloat16


def rms_norm(x, weight):
    return x * jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + EPS) * weight


def mm(a, w):
    return jnp.dot(a.astype(BF16), w, preferred_element_type=F32)


def run(x, seq_lens, k_cache, v_cache, attn_norm, ffn_norm, final_norm,
        wq, wk, wv, wo, w_gate, w_up, w_down):
    layers, batch, capacity, kv_heads, head_dim = k_cache.shape
    q_heads = wq.shape[2] // head_dim
    group = q_heads // kv_heads
    half = head_dim // 2
    scale = head_dim ** -0.5

    inv_freq = ROPE_THETA ** (-jnp.arange(half, dtype=F32) * 2.0 / head_dim)
    angle = seq_lens.astype(F32)[:, None] * inv_freq[None, :]          # [B, half]
    cos, sin = jnp.cos(angle)[:, None, :], jnp.sin(angle)[:, None, :]   # [B, 1, half]
    # Cached slots < seq_len are visible; the new token is the extra last column.
    visible = (jnp.arange(capacity) < seq_lens[:, None])[:, None, None, :]   # [B, 1, 1, C]

    h = x.astype(F32)
    new_k, new_v = [], []
    for l in range(layers):
        a = rms_norm(h, attn_norm[l])
        q = mm(a, wq[l]).reshape(batch, q_heads, head_dim)
        k = mm(a, wk[l]).reshape(batch, kv_heads, head_dim)
        v = mm(a, wv[l]).reshape(batch, kv_heads, head_dim)
        q1, q2 = q[..., :half], q[..., half:]
        q = jnp.concatenate([q1 * cos - q2 * sin, q2 * cos + q1 * sin], axis=-1)
        k1, k2 = k[..., :half], k[..., half:]
        k = jnp.concatenate([k1 * cos - k2 * sin, k2 * cos + k1 * sin], axis=-1)
        k = k.astype(BF16)
        v = v.astype(BF16)
        new_k.append(k)
        new_v.append(v)
        qg = q.astype(BF16).reshape(batch, kv_heads, group, head_dim)
        # Scores straight out of the cache (no concatenated copy) plus the single new-token column,
        # then one softmax over the C+1 columns, expressed as the usual max/sum combine.
        sc = jnp.einsum("bkgd,bckd->bkgc", qg, k_cache[l], preferred_element_type=F32) * scale
        sn = jnp.einsum("bkgd,bkd->bkg", qg, k, preferred_element_type=F32) * scale
        sc = jnp.where(visible, sc, -jnp.inf)
        m = jnp.maximum(jnp.max(sc, axis=-1), sn)                     # [B, KVH, G]
        e = jnp.exp(sc - m[..., None])                                # masked columns give exactly 0
        en = jnp.exp(sn - m)
        denom = jnp.sum(e, axis=-1) + en
        pn = (e / denom[..., None]).astype(BF16)
        attn = jnp.einsum("bkgc,bckd->bkgd", pn, v_cache[l], preferred_element_type=F32)
        attn = attn + (en / denom).astype(BF16)[..., None] * v[:, :, None, :].astype(F32)
        h = h + mm(attn.reshape(batch, q_heads * head_dim), wo[l])

        f = rms_norm(h, ffn_norm[l])
        h = h + mm(jax.nn.silu(mm(f, w_gate[l])) * mm(f, w_up[l]), w_down[l])

    return rms_norm(h, final_norm), jnp.stack(new_k), jnp.stack(new_v)

"""dense_decoder_stack_decode: unrolled whole-stack JAX program.

Same math and bf16 rounding points as the contract, but the KV cache is attended in place:
the baseline concatenates cache + new row ([B, C+1, KVH, D]) in every layer, which copies the
whole cache twice per layer per tensor (read + write). Here the cached part and the new token
are scored/accumulated separately and the softmax is normalised over both, so the cache is read
exactly once and never copied.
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
    angle = seq_lens.astype(F32)[:, None] * inv_freq[None, :]              # [B, half]
    cos = jnp.cos(angle)
    sin = jnp.sin(angle)
    visible = jnp.arange(capacity)[None, :] < seq_lens[:, None]            # [B, C]
    visible = visible[:, None, None, :]                                    # [B, 1, 1, C]

    h = x.astype(F32)
    new_k, new_v = [], []
    for l in range(layers):
        a = rms_norm(h, attn_norm[l])
        q = mm(a, wq[l]).reshape(batch, kv_heads, group, head_dim)
        k = mm(a, wk[l]).reshape(batch, kv_heads, head_dim)
        v = mm(a, wv[l]).reshape(batch, kv_heads, head_dim)

        cq, sq = cos[:, None, None, :], sin[:, None, None, :]              # [B, 1, 1, half]
        q1, q2 = q[..., :half], q[..., half:]
        q = jnp.concatenate([q1 * cq - q2 * sq, q2 * cq + q1 * sq], axis=-1).astype(BF16)
        ck, sk = cos[:, None, :], sin[:, None, :]                          # [B, 1, half]
        k1, k2 = k[..., :half], k[..., half:]
        k = jnp.concatenate([k1 * ck - k2 * sk, k2 * ck + k1 * sk], axis=-1).astype(BF16)
        v = v.astype(BF16)
        new_k.append(k)
        new_v.append(v)

        # scores over the cached prefix (read in place, no concat), plus the new token's own score
        sc = jnp.einsum("bkgd,bckd->bkgc", q, k_cache[l], preferred_element_type=F32)
        sc = jnp.where(visible, sc * scale, -jnp.inf)
        sn = jnp.einsum("bkgd,bkd->bkg", q, k, preferred_element_type=F32) * scale
        m = jnp.maximum(jnp.max(sc, axis=-1), sn)                          # [B, KVH, G]
        ec = jnp.exp(sc - m[..., None])
        en = jnp.exp(sn - m)
        denom = jnp.sum(ec, axis=-1) + en
        pc = (ec / denom[..., None]).astype(BF16)
        pn = (en / denom).astype(BF16).astype(F32)                         # bf16 probs, as contracted
        attn = (jnp.einsum("bkgc,bckd->bkgd", pc, v_cache[l], preferred_element_type=F32)
                + pn[..., None] * v.astype(F32)[:, :, None, :])
        h = h + mm(attn.reshape(batch, q_heads * head_dim), wo[l])

        f = rms_norm(h, ffn_norm[l])
        h = h + mm(jax.nn.silu(mm(f, w_gate[l])) * mm(f, w_up[l]), w_down[l])

    return rms_norm(h, final_norm), jnp.stack(new_k), jnp.stack(new_v)

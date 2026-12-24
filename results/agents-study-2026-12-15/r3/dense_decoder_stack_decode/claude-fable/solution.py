"""dense_decoder_stack_decode: XLA stack with a copy-free attention for long single-sequence caches.

The weight stream (seven dots per layer on leading-dim slices of the stacked weights) is the baseline's:
it could not be measured here, so it is kept. What changes is the attention on the bucket where the cache
is a large share of the bytes (batch 1, capacity >= 4096):

* the baseline concatenates the new token onto the cache and contracts with the KV head as a batch
  dimension, which needs a transposed, materialised copy of K and of V per layer;
* here K and V are only reshaped ([C, KVH, D] -> [C, KVH*D], no data movement) and used in canonical
  matmuls: scores = K @ Qblock, with Qblock [KVH*D, QH] holding each query in its KV head's rows and zeros
  elsewhere (exact: zeros add nothing to the f32 accumulation), and attn = P^T @ V, from which the
  per-head diagonal blocks are taken. The new token's score and value are added separately.

Rounding points are the contract's: bf16 operands for every matmul, bf16 query for the scores, bf16
probabilities before the values; norms, RoPE, softmax and the residual stream are float32.
"""
import jax
import jax.numpy as jnp
import numpy as np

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


def attention_concat(q, k, v, kc, vc, visible, group):
    """The baseline's attention. q [B, QH, D] f32; k, v [B, KVH, D] bf16; kc, vc [B, C, KVH, D] bf16."""
    batch, _, kv_heads, head_dim = kc.shape
    keys = jnp.concatenate([kc, k[:, None]], axis=1)                                # [B, C+1, KVH, D]
    values = jnp.concatenate([vc, v[:, None]], axis=1)
    qg = q.astype(BF16).reshape(batch, kv_heads, group, head_dim)
    scores = jnp.einsum("bkgd,bckd->bkgc", qg, keys, preferred_element_type=F32) * head_dim ** -0.5
    mask = jnp.concatenate([visible, jnp.ones((batch, 1), bool)], axis=1)[:, None, None, :]
    p = jax.nn.softmax(jnp.where(mask, scores, -jnp.inf), axis=-1)
    attn = jnp.einsum("bkgc,bckd->bkgd", p.astype(BF16), values, preferred_element_type=F32)
    return attn.reshape(batch, kv_heads * group * head_dim)


def attention_dense(q, k, v, kc, vc, visible, group):
    """Same result without copying the cache: canonical matmuls on K and V reshaped to [C, KVH*D]."""
    batch, capacity, kv_heads, head_dim = kc.shape
    q_heads = kv_heads * group
    kv_dim = kv_heads * head_dim
    scale = head_dim ** -0.5
    qb = q.astype(BF16)                                                              # [B, QH, D]

    # Qblock[b, kv*D + d, h] = q[b, h, d] if h // group == kv else 0.
    own = np.arange(kv_heads)[:, None] == (np.arange(q_heads)[None, :] // group)    # [KVH, QH]
    q_t = jnp.swapaxes(qb, 1, 2)                                                     # [B, D, QH]
    q_block = jnp.where(own[None, :, None, :], q_t[:, None, :, :], jnp.zeros((), BF16))
    q_block = q_block.reshape(batch, kv_dim, q_heads)

    keys = kc.reshape(batch, capacity, kv_dim)
    values = vc.reshape(batch, capacity, kv_dim)
    if batch == 1:
        scores = jnp.dot(keys[0], q_block[0], preferred_element_type=F32)[None]     # [1, C, QH]
    else:
        scores = jnp.matmul(keys, q_block, preferred_element_type=F32)              # [B, C, QH]
    scores = jnp.swapaxes(scores, 1, 2) * scale                                      # [B, QH, C]
    scores = jnp.where(visible[:, None, :], scores, -jnp.inf)

    # The new token: its own key and value, always visible.
    k_own = jnp.repeat(k, group, axis=1).astype(F32)                                 # [B, QH, D]
    s_self = jnp.sum(qb.astype(F32) * k_own, axis=-1) * scale                        # [B, QH]

    m = jnp.maximum(jnp.max(scores, axis=-1), s_self)                                # [B, QH], finite
    e = jnp.exp(scores - m[:, :, None])
    e_self = jnp.exp(s_self - m)
    inv = 1.0 / (jnp.sum(e, axis=-1) + e_self)
    p = (e * inv[:, :, None]).astype(BF16)                                           # [B, QH, C]
    p_self = (e_self * inv).astype(BF16).astype(F32)                                 # [B, QH]

    if batch == 1:
        full = jnp.dot(p[0], values[0], preferred_element_type=F32)[None]           # [1, QH, KVH*D]
    else:
        full = jnp.matmul(p, values, preferred_element_type=F32)
    full = full.reshape(batch, kv_heads, group, kv_heads, head_dim)
    attn = jnp.stack([full[:, i, :, i, :] for i in range(kv_heads)], axis=1)        # [B, KVH, G, D]
    attn = attn + p_self.reshape(batch, kv_heads, group, 1) * v.astype(F32)[:, :, None, :]
    return attn.reshape(batch, q_heads * head_dim)


def decode(attention, x, seq_lens, k_cache, v_cache, attn_norm, ffn_norm, final_norm,
           wq, wk, wv, wo, w_gate, w_up, w_down):
    layers, batch, capacity, kv_heads, head_dim = k_cache.shape
    q_heads = wq.shape[2] // head_dim
    group = q_heads // kv_heads
    visible = jnp.arange(capacity)[None, :] < seq_lens[:, None]                     # [B, C]
    h = x.astype(F32)
    new_k, new_v = [], []
    for l in range(layers):
        a = rms_norm(h, attn_norm[l])
        q = rope(mm(a, wq[l]).reshape(batch, q_heads, head_dim), seq_lens)
        k = rope(mm(a, wk[l]).reshape(batch, kv_heads, head_dim), seq_lens).astype(BF16)
        v = mm(a, wv[l]).reshape(batch, kv_heads, head_dim).astype(BF16)
        new_k.append(k)
        new_v.append(v)

        attn = attention(q, k, v, k_cache[l], v_cache[l], visible, group)
        h = h + mm(attn, wo[l])

        f = rms_norm(h, ffn_norm[l])
        h = h + mm(jax.nn.silu(mm(f, w_gate[l])) * mm(f, w_up[l]), w_down[l])

    return rms_norm(h, final_norm), jnp.stack(new_k), jnp.stack(new_v)


def run(x, seq_lens, k_cache, v_cache, attn_norm, ffn_norm, final_norm,
        wq, wk, wv, wo, w_gate, w_up, w_down):
    _, batch, capacity, _, _ = k_cache.shape
    # Shape bucket: the copy-free attention only where the cache is long and there is no batch
    # dimension in its matmuls; everywhere else the baseline's program, unchanged.
    attention = attention_dense if (batch == 1 and capacity >= 4096) else attention_concat
    return decode(attention, x, seq_lens, k_cache, v_cache, attn_norm, ffn_norm, final_norm,
                  wq, wk, wv, wo, w_gate, w_up, w_down)

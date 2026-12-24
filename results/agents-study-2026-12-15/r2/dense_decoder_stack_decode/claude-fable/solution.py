"""Dense decoder stack, one decode token: XLA program with single-pass attention over the KV cache.

The weight matmuls are the baseline's (XLA already streams them well). The attention is rewritten so
the cache is read exactly once per layer, in its stored layout, by two canonical matmuls:

  scores[b, c, q]  = K[b] (C x kv_dim)  @  Qbd[b] (kv_dim x q_heads)       (block-diagonal query matrix)
  out[b, q, :]     = P[b]^T (q_heads x C)  @  V[b] (C x kv_dim)            (diagonal blocks are kept)

The cache `[C, kv_heads, head_dim]` is only reshaped (free) to `[C, kv_dim]`: no concatenate with the new
token (its score/value are handled analytically in the softmax), and no transpose of the cache. The
off-block products multiply by exact zeros, so the float32 accumulation is unchanged.
"""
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


def bmm(a, b):
    """[B, M, K] @ [B, K, N] -> [B, M, N] float32; a plain 2-D matmul when B == 1."""
    if a.shape[0] == 1:
        return jnp.dot(a[0], b[0], preferred_element_type=F32)[None]
    return jax.lax.dot_general(a, b, (((2,), (1,)), ((0,), (0,))), preferred_element_type=F32)


def run(x, seq_lens, k_cache, v_cache, attn_norm, ffn_norm, final_norm,
        wq, wk, wv, wo, w_gate, w_up, w_down):
    layers, batch, capacity, kv_heads, head_dim = k_cache.shape
    q_heads = wq.shape[2] // head_dim
    group = q_heads // kv_heads
    kv_dim = kv_heads * head_dim
    scale = head_dim ** -0.5

    # The cache as [L, B, C, kv_dim] matrices: a reshape of the stored layout, no data movement.
    kc = k_cache.reshape(layers, batch, capacity, kv_dim)
    vc = v_cache.reshape(layers, batch, capacity, kv_dim)
    visible = (jnp.arange(capacity)[None, :] < seq_lens[:, None])[:, :, None]      # [B, C, 1]
    same_head = jnp.eye(kv_heads, dtype=bool)[None, :, None, :, None]              # [1, KVH', 1, KVH, 1]

    h = x.astype(F32)
    new_k, new_v = [], []
    for l in range(layers):
        a = rms_norm(h, attn_norm[l])
        q = rope(mm(a, wq[l]).reshape(batch, q_heads, head_dim), seq_lens)
        k = rope(mm(a, wk[l]).reshape(batch, kv_heads, head_dim), seq_lens).astype(BF16)
        v = mm(a, wv[l]).reshape(batch, kv_heads, head_dim).astype(BF16)
        new_k.append(k)
        new_v.append(v)

        qb = q.astype(BF16).reshape(batch, kv_heads, group, head_dim)
        # Block-diagonal query matrix: qbd[b, (k', d), (k, g)] = q[b, k, g, d] if k' == k else 0.
        qt = qb.transpose(0, 3, 1, 2)[:, None]                                     # [B, 1, D, KVH, G]
        qbd = jnp.where(same_head, qt, jnp.zeros((), BF16)).reshape(batch, kv_dim, q_heads)

        s_cache = bmm(kc[l], qbd) * scale                                          # [B, C, QH]
        s_self = (jnp.einsum("bkgd,bkd->bkg", qb, k, preferred_element_type=F32) * scale
                  ).reshape(batch, q_heads)                                        # [B, QH]

        s_cache = jnp.where(visible, s_cache, -jnp.inf)
        m = jnp.maximum(jnp.max(s_cache, axis=1), s_self)                          # [B, QH]
        e_cache = jnp.exp(s_cache - m[:, None, :])                                 # masked slots -> 0
        e_self = jnp.exp(s_self - m)
        inv = 1.0 / (jnp.sum(e_cache, axis=1) + e_self)                            # [B, QH]
        p_cache = jnp.swapaxes((e_cache * inv[:, None, :]).astype(BF16), 1, 2)     # [B, QH, C]
        p_self = (e_self * inv).astype(BF16).astype(F32)                           # [B, QH]

        full = bmm(p_cache, vc[l])                                                 # [B, QH, kv_dim]
        attn = jnp.concatenate(
            [full[:, i * group:(i + 1) * group, i * head_dim:(i + 1) * head_dim] for i in range(kv_heads)],
            axis=1)                                                                # [B, QH, D]
        attn = attn + p_self[:, :, None] * jnp.repeat(v.astype(F32), group, axis=1)
        h = h + mm(attn.reshape(batch, q_heads * head_dim), wo[l])

        f = rms_norm(h, ffn_norm[l])
        h = h + mm(jax.nn.silu(mm(f, w_gate[l])) * mm(f, w_up[l]), w_down[l])

    return rms_norm(h, final_norm), jnp.stack(new_k), jnp.stack(new_v)

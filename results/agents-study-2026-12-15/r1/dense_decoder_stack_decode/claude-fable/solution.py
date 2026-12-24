"""dense_decoder_stack_decode: unrolled XLA stack with a copy-free attention path.

The baseline concatenates the new token onto every layer's K and V cache and feeds the result to
einsums whose batch dims (b, kv_head) are not leading in the cache layout, so each layer's caches are
rewritten once (concat + transpose) before they are read: about 3x the cache bytes in HBM traffic.

Here the caches are only ever read, in place, as canonical matmul operands:
  scores = k_cache[l].reshape(B, C, KVH*D) @ Qbd          Qbd: block-diagonal queries [B, KVH*D, QH]
  attn   = P[B, QH, C] @ v_cache[l].reshape(B, C, KVH*D)  then the matching KV-head block is kept
and the new token's score / value are folded into the softmax and the output separately (exact f32
products of bf16 values). Every rounding point of the contract is unchanged.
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
    q_dim = wq.shape[2]
    q_heads = q_dim // head_dim
    group = q_heads // kv_heads
    kv_dim = kv_heads * head_dim
    half = head_dim // 2
    scale = head_dim ** -0.5

    # RoPE tables once for the whole stack (same position for every layer).
    inv_freq = ROPE_THETA ** (-jnp.arange(half, dtype=F32) * 2.0 / head_dim)
    angle = seq_lens[:, None, None].astype(F32) * inv_freq[None, None, :]
    cos, sin = jnp.cos(angle), jnp.sin(angle)                                       # [B, 1, half]

    def rope(t):
        t1, t2 = t[..., :half], t[..., half:]
        return jnp.concatenate([t1 * cos - t2 * sin, t2 * cos + t1 * sin], axis=-1)

    visible = (jnp.arange(capacity)[None, :] < seq_lens[:, None])[:, None, :]       # [B, 1, C]
    same_head = jnp.eye(kv_heads, dtype=bool)
    neg_inf = jnp.asarray(-jnp.inf, F32)

    h = x.astype(F32)
    new_k, new_v = [], []
    for l in range(layers):
        a = rms_norm(h, attn_norm[l])
        q = rope(mm(a, wq[l]).reshape(batch, q_heads, head_dim))
        k = rope(mm(a, wk[l]).reshape(batch, kv_heads, head_dim)).astype(BF16)
        v = mm(a, wv[l]).reshape(batch, kv_heads, head_dim).astype(BF16)
        new_k.append(k)
        new_v.append(v)

        # bf16 query, pre-scaled (a power of two: exact) -> [B, KVH, G, D]
        qg = (q.astype(BF16) * jnp.asarray(scale, BF16)).reshape(batch, kv_heads, group, head_dim)
        # Block-diagonal query matrix [B, KVH*D, KVH*G]: column (kv, g) is nonzero only in rows (kv, :).
        qt = jnp.transpose(qg, (0, 1, 3, 2))                                        # [B, KVH, D, G]
        qbd = jnp.where(same_head[None, :, None, :, None], qt[:, :, :, None, :],
                        jnp.zeros((), BF16)).reshape(batch, kv_dim, q_heads)

        keys = k_cache[l].reshape(batch, capacity, kv_dim)
        vals = v_cache[l].reshape(batch, capacity, kv_dim)
        if batch == 1:
            sc = jnp.dot(keys[0], qbd[0], preferred_element_type=F32)[None]         # [1, C, QH]
        else:
            sc = jnp.matmul(keys, qbd, preferred_element_type=F32)                  # [B, C, QH]
        sc = jnp.where(visible, jnp.swapaxes(sc, 1, 2), neg_inf)                    # [B, QH, C]
        # The new token's own score and value, exact in f32.
        s_new = jnp.sum(qg.astype(F32) * k.astype(F32)[:, :, None, :], axis=-1).reshape(batch, q_heads)

        m = jnp.maximum(jnp.max(sc, axis=-1), s_new)                                # [B, QH]
        e = jnp.exp(sc - m[:, :, None])
        e_new = jnp.exp(s_new - m)
        inv = 1.0 / (jnp.sum(e, axis=-1) + e_new)
        p = (e * inv[:, :, None]).astype(BF16)                                      # [B, QH, C]
        p_new = (e_new * inv).astype(BF16).astype(F32)                              # [B, QH]

        if batch == 1:
            av = jnp.dot(p[0], vals[0], preferred_element_type=F32)[None]           # [1, QH, KVH*D]
        else:
            av = jnp.matmul(p, vals, preferred_element_type=F32)                    # [B, QH, KVH*D]
        av = av.reshape(batch, kv_heads, group, kv_heads, head_dim)
        attn = jnp.sum(jnp.where(same_head[None, :, None, :, None], av, 0.0), axis=3)   # [B, KVH, G, D]
        attn = attn + p_new.reshape(batch, kv_heads, group, 1) * v.astype(F32)[:, :, None, :]
        h = h + mm(attn.reshape(batch, q_dim), wo[l])

        f = rms_norm(h, ffn_norm[l])
        h = h + mm(jax.nn.silu(mm(f, w_gate[l])) * mm(f, w_up[l]), w_down[l])

    return rms_norm(h, final_norm), jnp.stack(new_k), jnp.stack(new_v)

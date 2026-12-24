"""Hybrid GDN + attention stack decode: plain JAX/XLA, restructured to cut HBM traffic.

Same math and precision contract as the baseline. Differences (all on the cache/state side; the
weight matmuls are the baseline's):
  * attention scores/values are taken straight from the KV cache in its native layout (no concat of
    the new row, no per-head transposes): K as [B, C, KH*D] @ block-diagonal query, P @ V as
    [B, Q, C] @ [B, C, KH*D]; the token's own row is handled separately in closed form.
  * k.S and q.S of a GDN layer are one float32 dot over the state instead of two.
  * the state update S' = g S + k^T v' never feeds a later layer, so it is done once for all GDN
    layers as a single fused elementwise pass over rec_state (no per-layer results to stack).
  * the width-4 depthwise conv is four fused multiply-adds instead of a batched dot.
"""
import jax
import jax.numpy as jnp

EPS = 1e-6
ROPE_THETA = 10000000.0
ROPE_DIM = 64
ATTENTION_EVERY = 4
F32 = jnp.float32
BF16 = jnp.bfloat16
HIGHEST = jax.lax.Precision.HIGHEST


def rms_norm(x, weight):
    return x * jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + EPS) * weight


def l2_norm(x):
    return x * jax.lax.rsqrt(jnp.sum(x * x, axis=-1, keepdims=True) + EPS)


def rope(x, positions):
    half = ROPE_DIM // 2
    inv_freq = ROPE_THETA ** (-jnp.arange(half, dtype=F32) * 2.0 / ROPE_DIM)
    angle = positions[:, None, None].astype(F32) * inv_freq[None, None, :]
    cos, sin = jnp.cos(angle), jnp.sin(angle)
    x1, x2, rest = x[..., :half], x[..., half:ROPE_DIM], x[..., ROPE_DIM:]
    return jnp.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin, rest], axis=-1)


def mm(a, w):
    return jnp.dot(a.astype(BF16), w, preferred_element_type=F32)


def attention(q, k, v, k_cache, v_cache, visible, group):
    """q [B, Q, D] f32; k, v [B, KH, D] bf16 (the new rows); caches [B, C, KH, D] bf16.

    Returns the attention output [B, Q, D] f32 over the visible cache slots and the token itself.
    """
    batch, q_heads, head_dim = q.shape
    capacity, kv_heads = k_cache.shape[1], k_cache.shape[2]
    scale = head_dim ** -0.5
    qb = q.astype(BF16)
    q32 = qb.astype(F32)
    k32 = jnp.repeat(k.astype(F32), group, axis=1)                         # [B, Q, D]
    v32 = jnp.repeat(v.astype(F32), group, axis=1)

    # Block-diagonal query [B, KH*D, Q]: column j holds query j in the rows of its kv head.
    onehot = (jnp.arange(kv_heads)[:, None] == (jnp.arange(q_heads) // group)[None, :]).astype(F32)
    qm = (onehot[None, :, None, :] * jnp.swapaxes(q32, 1, 2)[:, None, :, :])
    qm = qm.reshape(batch, kv_heads * head_dim, q_heads).astype(BF16)

    keys = k_cache.reshape(batch, capacity, kv_heads * head_dim)
    values = v_cache.reshape(batch, capacity, kv_heads * head_dim)

    scores = jnp.einsum("bcx,bxq->bcq", keys, qm, preferred_element_type=F32)   # [B, C, Q]
    scores = jnp.swapaxes(scores, 1, 2) * scale                                 # [B, Q, C]
    scores = jnp.where(visible[:, None, :], scores, -jnp.inf)
    s_self = jnp.sum(q32 * k32, axis=-1) * scale                                # [B, Q]

    m = jnp.maximum(jnp.max(scores, axis=-1), s_self)
    e = jnp.exp(scores - m[..., None])
    e_self = jnp.exp(s_self - m)
    inv = 1.0 / (jnp.sum(e, axis=-1) + e_self)
    p = (e * inv[..., None]).astype(BF16)                                       # [B, Q, C]
    p_self = (e_self * inv).astype(BF16).astype(F32)                            # [B, Q]

    out = jnp.einsum("bqc,bcx->bqx", p, values, preferred_element_type=F32)     # [B, Q, KH*D]
    out = out.reshape(batch, kv_heads, group, kv_heads, head_dim)
    out = jnp.stack([out[:, kh, :, kh, :] for kh in range(kv_heads)], axis=1)   # [B, KH, G, D]
    return out.reshape(batch, q_heads, head_dim) + p_self[..., None] * v32


def run(x, seq_lens, k_cache, v_cache, conv_state, rec_state, attn_norm, ffn_norm, final_norm,
        q_norm, k_norm, wq, wk, wv, wo, w_qkv, w_z, w_b, w_a, conv_w, a_log, dt_bias, o_norm, w_out,
        w_gate, w_up, w_down):
    layers = attn_norm.shape[0]
    _, batch, capacity, kv_heads, head_dim = k_cache.shape
    q_heads = wq.shape[2] // (2 * head_dim)
    group = q_heads // kv_heads
    nv, dk, dv = rec_state.shape[2:]
    nkq = (w_qkv.shape[2] - nv * dv) // (2 * dk)
    rep = nv // nkq
    visible = jnp.arange(capacity)[None, :] < seq_lens[:, None]

    h = x.astype(F32)
    new_k, new_v = [], []
    qkv_rows, decays, k_rows, v_rows = [], [], [], []
    ia = ig = 0
    for i in range(layers):
        a = rms_norm(h, attn_norm[i])
        if i % ATTENTION_EVERY == ATTENTION_EVERY - 1:
            qg = mm(a, wq[ia]).reshape(batch, q_heads, 2 * head_dim)
            q = rope(rms_norm(qg[..., :head_dim], q_norm[ia]), seq_lens)
            gate = qg[..., head_dim:]
            k = mm(a, wk[ia]).reshape(batch, kv_heads, head_dim)
            k = rope(rms_norm(k, k_norm[ia]), seq_lens).astype(BF16)
            v = mm(a, wv[ia]).reshape(batch, kv_heads, head_dim).astype(BF16)
            new_k.append(k)
            new_v.append(v)
            attn = attention(q, k, v, k_cache[ia], v_cache[ia], visible, group)
            attn = attn * jax.nn.sigmoid(gate)
            h = h + mm(attn.reshape(batch, q_heads * head_dim), wo[ia])
            ia += 1
        else:
            qkv = mm(a, w_qkv[ig])                                              # [B, C]
            cs = conv_state[ig]
            cw = conv_w[ig].astype(F32)
            act = jax.nn.silu(cs[:, 0] * cw[:, 0] + cs[:, 1] * cw[:, 1] + cs[:, 2] * cw[:, 2]
                              + qkv * cw[:, 3])
            q = act[:, :nkq * dk].reshape(batch, nkq, dk)
            k = act[:, nkq * dk:2 * nkq * dk].reshape(batch, nkq, dk)
            if rep > 1:
                q = jnp.repeat(q, rep, axis=1)
                k = jnp.repeat(k, rep, axis=1)
            v = act[:, 2 * nkq * dk:].reshape(batch, nv, dv)
            q = l2_norm(q) * dk ** -0.5
            k = l2_norm(k)
            beta = jax.nn.sigmoid(mm(a, w_b[ig]))
            decay = jnp.exp(-jnp.exp(a_log[ig]) * jax.nn.softplus(mm(a, w_a[ig]) + dt_bias[ig]))
            kq = jnp.stack([k, q], axis=2)                                      # [B, NV, 2, DK]
            kqs = jnp.einsum("bhnk,bhkv->bhnv", kq, rec_state[ig], precision=HIGHEST)
            ks, qs = kqs[:, :, 0], kqs[:, :, 1]
            v_new = beta[..., None] * (v - decay[..., None] * ks)
            out = decay[..., None] * qs + jnp.sum(q * k, -1)[..., None] * v_new
            o = rms_norm(out, o_norm[ig]) * jax.nn.silu(mm(a, w_z[ig]).reshape(batch, nv, dv))
            h = h + mm(o.reshape(batch, nv * dv), w_out[ig])
            qkv_rows.append(qkv)
            decays.append(decay)
            k_rows.append(k)
            v_rows.append(v_new)
            ig += 1
        f = rms_norm(h, ffn_norm[i])
        h = h + mm(jax.nn.silu(mm(f, w_gate[i])) * mm(f, w_up[i]), w_down[i])

    # Deferred state writes: one fused pass over each state array.
    g_all = jnp.stack(decays)                                                   # [L, B, NV]
    k_all = jnp.stack(k_rows)                                                   # [L, B, NV, DK]
    v_all = jnp.stack(v_rows)                                                   # [L, B, NV, DV]
    new_rec = g_all[..., None, None] * rec_state + k_all[..., :, None] * v_all[..., None, :]
    new_conv = jnp.concatenate([conv_state[:, :, 1:, :], jnp.stack(qkv_rows)[:, :, None, :]], axis=2)
    return (rms_norm(h, final_norm), jnp.stack(new_k), jnp.stack(new_v), new_conv, new_rec)

"""Hybrid Gated DeltaNet + attention decode stack, one token per request.

Same math as the plain-JAX baseline, but with the traffic that the baseline wastes removed:
  * the attention layer reads the KV cache in place (masked) and adds the self term as a scalar
    instead of materialising a (capacity+1)-long concatenated copy of every cache, which at
    capacity 4096 costs as much again as the cache read itself;
  * the float32 reductions in the GDN recurrence (k S, q S, the width-4 conv) are broadcast
    multiplies reduced in place instead of float32 dots that the TPU emulates with several bf16
    MXU passes, so no float32 dot emulation is on the critical path.
The layer loop, the state stacking and the weight matmuls follow the baseline exactly.
"""
import jax
import jax.numpy as jnp

EPS = 1e-6
ROPE_THETA = 10000000.0
ROPE_DIM = 64
ATTENTION_EVERY = 4
F32 = jnp.float32
BF16 = jnp.bfloat16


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


def attention(a, k_cache, v_cache, seq_lens, mask, q_norm, k_norm, wq, wk, wv, wo,
              batch, q_heads, kv_heads, head_dim):
    group = q_heads // kv_heads
    qg = mm(a, wq).reshape(batch, q_heads, 2 * head_dim)
    q = rope(rms_norm(qg[..., :head_dim], q_norm), seq_lens)
    gate = qg[..., head_dim:]
    k = rope(rms_norm(mm(a, wk).reshape(batch, kv_heads, head_dim), k_norm), seq_lens).astype(BF16)
    v = mm(a, wv).reshape(batch, kv_heads, head_dim).astype(BF16)
    scale = head_dim ** -0.5
    qb = q.astype(BF16).reshape(batch, kv_heads, group, head_dim)
    scores = jnp.einsum("bkgd,bckd->bkgc", qb, k_cache, preferred_element_type=F32) * scale
    self_score = jnp.einsum("bkgd,bkd->bkg", qb, k, preferred_element_type=F32) * scale
    scores = jnp.where(mask, scores, -jnp.inf)
    m = jnp.maximum(jnp.max(scores, axis=-1), self_score)
    e = jnp.exp(scores - m[..., None])
    es = jnp.exp(self_score - m)
    denom = jnp.sum(e, axis=-1) + es
    p = (e / denom[..., None]).astype(BF16)
    attn = jnp.einsum("bkgc,bckd->bkgd", p, v_cache, preferred_element_type=F32)
    attn = attn + (es / denom)[..., None] * v[..., None, :]
    attn = attn.reshape(batch, q_heads, head_dim) * jax.nn.sigmoid(gate)
    return mm(attn.reshape(batch, q_heads * head_dim), wo), k, v


def gdn(a, conv_state, rec_state, w_qkv, w_z, w_b, w_a, conv_w, a_log, dt_bias, o_norm, w_out):
    batch = a.shape[0]
    nv, dk, dv = rec_state.shape[1:]
    nkq = (w_qkv.shape[1] - nv * dv) // (2 * dk)
    qkv = mm(a, w_qkv)
    window = jnp.concatenate([conv_state, qkv[:, None]], axis=1)                  # [B, 4, C]
    # width-4 depthwise conv: a broadcast multiply reduced over the 4 taps (float32, fused)
    act = jax.nn.silu(jnp.sum(window * conv_w.T[None].astype(F32), axis=1))
    if nkq == nv:
        q = act[:, :nkq * dk].reshape(batch, nv, dk)
        k = act[:, nkq * dk:2 * nkq * dk].reshape(batch, nv, dk)
    else:
        q = jnp.repeat(act[:, :nkq * dk].reshape(batch, nkq, dk), nv // nkq, axis=1)
        k = jnp.repeat(act[:, nkq * dk:2 * nkq * dk].reshape(batch, nkq, dk), nv // nkq, axis=1)
    v = act[:, 2 * nkq * dk:].reshape(batch, nv, dv)
    q = l2_norm(q) * dk ** -0.5
    k = l2_norm(k)
    beta = jax.nn.sigmoid(mm(a, w_b))
    decay = jnp.exp(-jnp.exp(a_log) * jax.nn.softplus(mm(a, w_a) + dt_bias))
    # k S and q S as broadcast multiplies reduced over the key dim: one float32 read of the state
    # each, no MXU emulation of a float32 dot.
    ks = jnp.sum(k[..., :, None] * rec_state, axis=-2)
    qs = jnp.sum(q[..., :, None] * rec_state, axis=-2)
    v_new = beta[..., None] * (v - decay[..., None] * ks)
    out = decay[..., None] * qs + jnp.sum(q * k, -1)[..., None] * v_new
    rec_new = decay[..., None, None] * rec_state + k[..., :, None] * v_new[..., None, :]
    o = rms_norm(out, o_norm) * jax.nn.silu(mm(a, w_z).reshape(batch, nv, dv))
    return mm(o.reshape(batch, nv * dv), w_out), window[:, 1:], rec_new


def run(x, seq_lens, k_cache, v_cache, conv_state, rec_state, attn_norm, ffn_norm, final_norm,
        q_norm, k_norm, wq, wk, wv, wo, w_qkv, w_z, w_b, w_a, conv_w, a_log, dt_bias, o_norm, w_out,
        w_gate, w_up, w_down):
    layers = attn_norm.shape[0]
    n_attn, batch, capacity, kv_heads, head_dim = k_cache.shape
    q_heads = wq.shape[2] // (2 * head_dim)
    mask = (jnp.arange(capacity)[None, :] < seq_lens[:, None])[:, None, None, :]
    h = x.astype(F32)
    new_k, new_v, new_conv, new_rec = [], [], [], []
    ia = ig = 0
    for i in range(layers):
        a = rms_norm(h, attn_norm[i])
        if i % ATTENTION_EVERY == ATTENTION_EVERY - 1:
            mix, k, v = attention(a, k_cache[ia], v_cache[ia], seq_lens, mask,
                                  q_norm[ia], k_norm[ia], wq[ia], wk[ia], wv[ia], wo[ia],
                                  batch, q_heads, kv_heads, head_dim)
            new_k.append(k)
            new_v.append(v)
            ia += 1
        else:
            mix, conv_new, rec_new = gdn(a, conv_state[ig], rec_state[ig], w_qkv[ig], w_z[ig], w_b[ig],
                                         w_a[ig], conv_w[ig], a_log[ig], dt_bias[ig], o_norm[ig],
                                         w_out[ig])
            new_conv.append(conv_new)
            new_rec.append(rec_new)
            ig += 1
        h = h + mix
        f = rms_norm(h, ffn_norm[i])
        h = h + mm(jax.nn.silu(mm(f, w_gate[i])) * mm(f, w_up[i]), w_down[i])
    return (rms_norm(h, final_norm), jnp.stack(new_k), jnp.stack(new_v),
            jnp.stack(new_conv), jnp.stack(new_rec))

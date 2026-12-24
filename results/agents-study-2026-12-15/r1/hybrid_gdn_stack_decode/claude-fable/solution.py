"""Hybrid GDN + attention stack decode: plain JAX/XLA, restructured to remove full-size copies.

Same weight-matmul path as the baseline (XLA streams the weights); the differences are all
"less HBM traffic" changes on the per-request state and cache:
  * attention scores/values are taken straight from the cache (no [cache | new row] concatenate,
    which copied every K and V cache); the token's own row is a separate softmax term;
  * the recurrent state is written once, by a single fused elementwise op over all GDN layers
    at the end (no per-layer result + stack copy);
  * k.S and q.S come from one float32 (HIGHEST) einsum per layer instead of two;
  * the width-4 depthwise conv is four fused elementwise terms (no window concatenate / dot).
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


def rope(x, cos, sin):
    half = ROPE_DIM // 2
    x1, x2, rest = x[..., :half], x[..., half:ROPE_DIM], x[..., ROPE_DIM:]
    return jnp.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin, rest], axis=-1)


def mm(a, w):
    return jnp.dot(a.astype(BF16), w, preferred_element_type=F32)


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
    scale = head_dim ** -0.5

    visible = (jnp.arange(capacity)[None, :] < seq_lens[:, None])[:, None, None, :]   # [B,1,1,C]
    half = ROPE_DIM // 2
    inv_freq = ROPE_THETA ** (-jnp.arange(half, dtype=F32) * 2.0 / ROPE_DIM)
    angle = seq_lens[:, None, None].astype(F32) * inv_freq[None, None, :]
    cos, sin = jnp.cos(angle), jnp.sin(angle)

    h = x.astype(F32)
    new_k, new_v = [], []
    qkv_rows, decays, keys_l, vnews = [], [], [], []
    ia = ig = 0
    for i in range(layers):
        a = rms_norm(h, attn_norm[i])
        if i % ATTENTION_EVERY == ATTENTION_EVERY - 1:
            qg = mm(a, wq[ia]).reshape(batch, q_heads, 2 * head_dim)
            q = rope(rms_norm(qg[..., :head_dim], q_norm[ia]), cos, sin)
            gate = qg[..., head_dim:]
            k = mm(a, wk[ia]).reshape(batch, kv_heads, head_dim)
            k = rope(rms_norm(k, k_norm[ia]), cos, sin).astype(BF16)
            v = mm(a, wv[ia]).reshape(batch, kv_heads, head_dim).astype(BF16)
            new_k.append(k)
            new_v.append(v)
            qb = q.astype(BF16).reshape(batch, kv_heads, group, head_dim)
            # cache positions, read in place
            s_cache = jnp.einsum("bkgd,bckd->bkgc", qb, k_cache[ia], preferred_element_type=F32) * scale
            s_cache = jnp.where(visible, s_cache, -jnp.inf)
            # the token itself (bf16-rounded operands, float32 accumulation)
            s_self = jnp.sum(qb.astype(F32) * k.astype(F32)[:, :, None, :], axis=-1) * scale   # [B,K,G]
            m = jnp.maximum(jnp.max(s_cache, axis=-1), s_self)
            e_cache = jnp.exp(s_cache - m[..., None])
            e_self = jnp.exp(s_self - m)
            inv = 1.0 / (jnp.sum(e_cache, axis=-1) + e_self)
            p_cache = (e_cache * inv[..., None]).astype(BF16)
            p_self = (e_self * inv).astype(BF16).astype(F32)
            attn = jnp.einsum("bkgc,bckd->bkgd", p_cache, v_cache[ia], preferred_element_type=F32)
            attn = attn + p_self[..., None] * v.astype(F32)[:, :, None, :]
            attn = attn.reshape(batch, q_heads, head_dim) * jax.nn.sigmoid(gate)
            h = h + mm(attn.reshape(batch, q_heads * head_dim), wo[ia])
            ia += 1
        else:
            qkv = mm(a, w_qkv[ig])                                           # [B, C]
            cs = conv_state[ig]                                              # [B, 3, C]
            cw = conv_w[ig].astype(F32)                                      # [C, 4]
            pre = (cs[:, 0] * cw[:, 0] + cs[:, 1] * cw[:, 1]) + (cs[:, 2] * cw[:, 2] + qkv * cw[:, 3])
            act = jax.nn.silu(pre)
            q = act[:, :nkq * dk].reshape(batch, nkq, dk)
            k = act[:, nkq * dk:2 * nkq * dk].reshape(batch, nkq, dk)
            v = act[:, 2 * nkq * dk:].reshape(batch, nv, dv)
            q = l2_norm(q) * dk ** -0.5
            k = l2_norm(k)
            if rep > 1:
                q = jnp.repeat(q, rep, axis=1)
                k = jnp.repeat(k, rep, axis=1)
            beta = jax.nn.sigmoid(mm(a, w_b[ig]))
            decay = jnp.exp(-jnp.exp(a_log[ig]) * jax.nn.softplus(mm(a, w_a[ig]) + dt_bias[ig]))
            kq = jnp.stack([k, q], axis=2)                                   # [B, NV, 2, DK]
            kqs = jnp.einsum("bhjk,bhkv->bhjv", kq, rec_state[ig], precision=HIGHEST)
            ks, qs = kqs[:, :, 0], kqs[:, :, 1]
            v_new = beta[..., None] * (v - decay[..., None] * ks)
            out = decay[..., None] * qs + jnp.sum(q * k, -1)[..., None] * v_new
            o = rms_norm(out, o_norm[ig]) * jax.nn.silu(mm(a, w_z[ig]).reshape(batch, nv, dv))
            h = h + mm(o.reshape(batch, nv * dv), w_out[ig])
            qkv_rows.append(qkv)
            decays.append(decay)
            keys_l.append(k)
            vnews.append(v_new)
            ig += 1
        f = rms_norm(h, ffn_norm[i])
        h = h + mm(jax.nn.silu(mm(f, w_gate[i])) * mm(f, w_up[i]), w_down[i])

    # States: written once, straight into the outputs.
    new_conv = jnp.concatenate([conv_state[:, :, 1:], jnp.stack(qkv_rows)[:, :, None, :]], axis=2)
    decay_all = jnp.stack(decays)[..., None, None]                           # [L, B, NV, 1, 1]
    k_all = jnp.stack(keys_l)[..., :, None]                                  # [L, B, NV, DK, 1]
    v_all = jnp.stack(vnews)[..., None, :]                                   # [L, B, NV, 1, DV]
    new_rec = decay_all * rec_state + k_all * v_all
    return (rms_norm(h, final_norm), jnp.stack(new_k), jnp.stack(new_v), new_conv, new_rec)

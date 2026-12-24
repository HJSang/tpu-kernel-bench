"""Hybrid GDN + attention decode stack.

Same math and lowering shape as the plain-JAX baseline, with two changes that remove real device
work: (1) the two state projections (k.S and q.S) are computed by a single batched dot so the
[batch, heads, 128, 128] float32 recurrent state is read once per layer instead of twice, and
(2) the two per-head gate projections (w_a, w_b) share one dot.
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


def gdn_layer(a, conv_state, rec_state, w_qkv, w_z, w_ab, conv_w, a_log, dt_bias, o_norm, w_out):
    batch = a.shape[0]
    nv, dk, dv = rec_state.shape[1:]
    nkq = (w_qkv.shape[1] - nv * dv) // (2 * dk)
    qkv = mm(a, w_qkv)
    window = jnp.concatenate([conv_state, qkv[:, None]], axis=1)                  # [B, 4, C]
    act = jax.nn.silu(jnp.einsum("btc,ct->bc", window, conv_w.astype(F32), precision=HIGHEST))
    q = jnp.repeat(act[:, :nkq * dk].reshape(batch, nkq, dk), nv // nkq, axis=1)
    k = jnp.repeat(act[:, nkq * dk:2 * nkq * dk].reshape(batch, nkq, dk), nv // nkq, axis=1)
    v = act[:, 2 * nkq * dk:].reshape(batch, nv, dv)
    q = l2_norm(q) * dk ** -0.5
    k = l2_norm(k)
    ab = mm(a, w_ab)
    beta = jax.nn.sigmoid(ab[:, :nv])
    decay = jnp.exp(-jnp.exp(a_log) * jax.nn.softplus(ab[:, nv:] + dt_bias))
    # one dot for both projections: the [B, NV, DK, DV] float32 state is read once, not twice
    kq = jnp.stack([k, q], axis=2)                                                # [B, NV, 2, DK]
    kqs = jnp.einsum("bhzk,bhkv->bhzv", kq, rec_state, precision=HIGHEST)
    ks, qs = kqs[:, :, 0], kqs[:, :, 1]
    v_new = beta[..., None] * (v - decay[..., None] * ks)
    out = decay[..., None] * qs + jnp.sum(q * k, -1)[..., None] * v_new
    rec_new = decay[..., None, None] * rec_state + k[..., :, None] * v_new[..., None, :]
    o = rms_norm(out, o_norm) * jax.nn.silu(mm(a, w_z).reshape(batch, nv, dv))
    return mm(o.reshape(batch, nv * dv), w_out), window[:, 1:], rec_new


def run(x, seq_lens, k_cache, v_cache, conv_state, rec_state, attn_norm, ffn_norm, final_norm,
        q_norm, k_norm, wq, wk, wv, wo, w_qkv, w_z, w_b, w_a, conv_w, a_log, dt_bias, o_norm, w_out,
        w_gate, w_up, w_down):
    layers = attn_norm.shape[0]
    _, batch, capacity, kv_heads, head_dim = k_cache.shape
    q_heads = wq.shape[2] // (2 * head_dim)
    group = q_heads // kv_heads
    visible = jnp.arange(capacity)[None, :] < seq_lens[:, None]
    mask = visible[:, None, None, :]
    w_ab = jnp.concatenate([w_b, w_a], axis=-1)                                   # [GDN, H, 2*NV]
    h = x.astype(F32)
    new_k, new_v, new_conv, new_rec = [], [], [], []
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
            # the self token is folded in arithmetically, so the cache is consumed in place (no
            # concatenated copy of the [B, C+1, kv, head_dim] keys/values per layer)
            qb = q.astype(BF16).reshape(batch, kv_heads, group, head_dim)
            scores = jnp.where(mask, jnp.einsum("bkgd,bckd->bkgc", qb, k_cache[ia],
                                                preferred_element_type=F32) * head_dim ** -0.5,
                               -jnp.inf)
            self_score = jnp.einsum("bkgd,bkd->bkg", qb, k, preferred_element_type=F32) * head_dim ** -0.5
            m = jnp.maximum(jnp.max(scores, axis=-1), self_score)
            e = jnp.exp(scores - m[..., None])
            es = jnp.exp(self_score - m)
            denom = jnp.sum(e, axis=-1) + es
            p = (e / denom[..., None]).astype(BF16)
            ps = (es / denom).astype(BF16)
            attn = jnp.einsum("bkgc,bckd->bkgd", p, v_cache[ia], preferred_element_type=F32)
            attn = (attn + ps[..., None] * v.astype(F32)[:, :, None, :]).reshape(batch, q_heads, head_dim)
            attn = attn * jax.nn.sigmoid(gate)
            h = h + mm(attn.reshape(batch, q_heads * head_dim), wo[ia])
            ia += 1
        else:
            out, conv, rec = gdn_layer(a, conv_state[ig], rec_state[ig], w_qkv[ig], w_z[ig], w_ab[ig],
                                       conv_w[ig], a_log[ig], dt_bias[ig], o_norm[ig], w_out[ig])
            new_conv.append(conv)
            new_rec.append(rec)
            h = h + out
            ig += 1
        f = rms_norm(h, ffn_norm[i])
        h = h + mm(jax.nn.silu(mm(f, w_gate[i])) * mm(f, w_up[i]), w_down[i])
    return (rms_norm(h, final_norm), jnp.stack(new_k), jnp.stack(new_v),
            jnp.stack(new_conv), jnp.stack(new_rec))

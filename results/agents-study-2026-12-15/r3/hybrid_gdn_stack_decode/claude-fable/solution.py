"""Hybrid GDN + attention stack decode for TPU v7x.

Batch 1 keeps the plain-JAX baseline graph (weight streaming dominates there and XLA's dot is already
close to the HBM rate). Larger batches use a graph that does strictly less memory traffic around the
same weight matmuls:
  * attention reads the KV cache in place (no cache+new-row concatenation; the token's own key/value
    is a separate softmax term),
  * the width-4 depthwise conv is four fused multiply-adds instead of a batched HIGHEST dot,
  * q.S and k.S come from one float32 dot over the state instead of two,
  * the new recurrent/conv states of all layers are written by one fused op each (no per-layer
    temporaries followed by a stack).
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


def rope_tables(positions):
    half = ROPE_DIM // 2
    inv_freq = ROPE_THETA ** (-jnp.arange(half, dtype=F32) * 2.0 / ROPE_DIM)
    angle = positions[:, None, None].astype(F32) * inv_freq[None, None, :]
    return jnp.cos(angle), jnp.sin(angle)


def rope_apply(x, cos, sin):
    half = ROPE_DIM // 2
    x1, x2, rest = x[..., :half], x[..., half:ROPE_DIM], x[..., ROPE_DIM:]
    return jnp.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin, rest], axis=-1)


def rope(x, positions):
    cos, sin = rope_tables(positions)
    return rope_apply(x, cos, sin)


def mm(a, w):
    return jnp.dot(a.astype(BF16), w, preferred_element_type=F32)


# ----------------------------------------------------------------------------------------------------
# Batch-1 path: the baseline graph.
# ----------------------------------------------------------------------------------------------------
def _gdn_layer_ref(a, conv_state, rec_state, w_qkv, w_z, w_b, w_a, conv_w, a_log, dt_bias, o_norm, w_out):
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
    beta = jax.nn.sigmoid(mm(a, w_b))
    decay = jnp.exp(-jnp.exp(a_log) * jax.nn.softplus(mm(a, w_a) + dt_bias))
    ks = jnp.einsum("bhk,bhkv->bhv", k, rec_state, precision=HIGHEST)
    qs = jnp.einsum("bhk,bhkv->bhv", q, rec_state, precision=HIGHEST)
    v_new = beta[..., None] * (v - decay[..., None] * ks)
    out = decay[..., None] * qs + jnp.sum(q * k, -1)[..., None] * v_new
    rec_new = decay[..., None, None] * rec_state + k[..., :, None] * v_new[..., None, :]
    o = rms_norm(out, o_norm) * jax.nn.silu(mm(a, w_z).reshape(batch, nv, dv))
    return mm(o.reshape(batch, nv * dv), w_out), window[:, 1:], rec_new


def _run_ref(x, seq_lens, k_cache, v_cache, conv_state, rec_state, attn_norm, ffn_norm, final_norm,
             q_norm, k_norm, wq, wk, wv, wo, w_qkv, w_z, w_b, w_a, conv_w, a_log, dt_bias, o_norm, w_out,
             w_gate, w_up, w_down):
    layers = attn_norm.shape[0]
    _, batch, capacity, kv_heads, head_dim = k_cache.shape
    q_heads = wq.shape[2] // (2 * head_dim)
    group = q_heads // kv_heads
    visible = jnp.arange(capacity)[None, :] < seq_lens[:, None]
    mask = jnp.concatenate([visible, jnp.ones((batch, 1), bool)], axis=1)[:, None, None, :]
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
            keys = jnp.concatenate([k_cache[ia], k[:, None]], axis=1)
            values = jnp.concatenate([v_cache[ia], v[:, None]], axis=1)
            qg = q.astype(BF16).reshape(batch, kv_heads, group, head_dim)
            scores = jnp.einsum("bkgd,bckd->bkgc", qg, keys, preferred_element_type=F32) * head_dim ** -0.5
            p = jax.nn.softmax(jnp.where(mask, scores, -jnp.inf), axis=-1)
            attn = jnp.einsum("bkgc,bckd->bkgd", p.astype(BF16), values, preferred_element_type=F32)
            attn = attn.reshape(batch, q_heads, head_dim) * jax.nn.sigmoid(gate)
            h = h + mm(attn.reshape(batch, q_heads * head_dim), wo[ia])
            ia += 1
        else:
            out, conv, rec = _gdn_layer_ref(a, conv_state[ig], rec_state[ig], w_qkv[ig], w_z[ig], w_b[ig],
                                            w_a[ig], conv_w[ig], a_log[ig], dt_bias[ig], o_norm[ig],
                                            w_out[ig])
            new_conv.append(conv)
            new_rec.append(rec)
            h = h + out
            ig += 1
        f = rms_norm(h, ffn_norm[i])
        h = h + mm(jax.nn.silu(mm(f, w_gate[i])) * mm(f, w_up[i]), w_down[i])
    return (rms_norm(h, final_norm), jnp.stack(new_k), jnp.stack(new_v),
            jnp.stack(new_conv), jnp.stack(new_rec))


# ----------------------------------------------------------------------------------------------------
# Batched path: same weight matmuls, less traffic around them.
# ----------------------------------------------------------------------------------------------------
def _gdn_layer_fast(a, conv_prev, rec_state, w_qkv, w_z, w_b, w_a, cw, a_log, dt_bias, o_norm, w_out):
    """conv_prev [B, 3, C] f32, cw [4, C] f32 (conv taps, oldest first). Returns the mixer output and the
    pieces the stack-level ops need: qkv row, decay, key and new value."""
    batch = a.shape[0]
    nv, dk, dv = rec_state.shape[1:]
    nkq = (w_qkv.shape[1] - nv * dv) // (2 * dk)
    qkv = mm(a, w_qkv)
    act = jax.nn.silu(conv_prev[:, 0] * cw[0] + conv_prev[:, 1] * cw[1] + conv_prev[:, 2] * cw[2]
                      + qkv * cw[3])
    q = act[:, :nkq * dk].reshape(batch, nkq, dk)
    k = act[:, nkq * dk:2 * nkq * dk].reshape(batch, nkq, dk)
    if nv != nkq:
        q = jnp.repeat(q, nv // nkq, axis=1)
        k = jnp.repeat(k, nv // nkq, axis=1)
    v = act[:, 2 * nkq * dk:].reshape(batch, nv, dv)
    q = l2_norm(q) * dk ** -0.5
    k = l2_norm(k)
    beta = jax.nn.sigmoid(mm(a, w_b))
    decay = jnp.exp(-jnp.exp(a_log) * jax.nn.softplus(mm(a, w_a) + dt_bias))
    kq = jnp.stack([k, q], axis=2)                                                # [B, NV, 2, DK]
    kqs = jnp.einsum("bhjk,bhkv->bhjv", kq, rec_state, precision=HIGHEST)         # one pass over the state
    ks, qs = kqs[:, :, 0], kqs[:, :, 1]
    v_new = beta[..., None] * (v - decay[..., None] * ks)
    out = decay[..., None] * qs + jnp.sum(q * k, -1)[..., None] * v_new
    o = rms_norm(out, o_norm) * jax.nn.silu(mm(a, w_z).reshape(batch, nv, dv))
    return mm(o.reshape(batch, nv * dv), w_out), qkv, decay, k, v_new


def _run_fast(x, seq_lens, k_cache, v_cache, conv_state, rec_state, attn_norm, ffn_norm, final_norm,
              q_norm, k_norm, wq, wk, wv, wo, w_qkv, w_z, w_b, w_a, conv_w, a_log, dt_bias, o_norm, w_out,
              w_gate, w_up, w_down):
    layers = attn_norm.shape[0]
    _, batch, capacity, kv_heads, head_dim = k_cache.shape
    q_heads = wq.shape[2] // (2 * head_dim)
    group = q_heads // kv_heads
    visible = (jnp.arange(capacity)[None, :] < seq_lens[:, None])[:, None, None, :]   # [B, 1, 1, C]
    cos, sin = rope_tables(seq_lens)
    conv_taps = jnp.transpose(conv_w.astype(F32), (0, 2, 1))                          # [GL, 4, C]
    scale = head_dim ** -0.5
    h = x.astype(F32)
    new_k, new_v, qkv_rows, decays, gdn_keys, gdn_vals = [], [], [], [], [], []
    ia = ig = 0
    for i in range(layers):
        a = rms_norm(h, attn_norm[i])
        if i % ATTENTION_EVERY == ATTENTION_EVERY - 1:
            qg = mm(a, wq[ia]).reshape(batch, q_heads, 2 * head_dim)
            q = rope_apply(rms_norm(qg[..., :head_dim], q_norm[ia]), cos, sin)
            gate = qg[..., head_dim:]
            k = mm(a, wk[ia]).reshape(batch, kv_heads, head_dim)
            k = rope_apply(rms_norm(k, k_norm[ia]), cos, sin).astype(BF16)
            v = mm(a, wv[ia]).reshape(batch, kv_heads, head_dim).astype(BF16)
            new_k.append(k)
            new_v.append(v)
            qb = q.astype(BF16).reshape(batch, kv_heads, group, head_dim)
            # Scores against the cache in place, and against the token's own key separately.
            s_cache = jnp.einsum("bkgd,bckd->bkgc", qb, k_cache[ia], preferred_element_type=F32) * scale
            s_cache = jnp.where(visible, s_cache, -jnp.inf)
            s_self = jnp.sum(qb.astype(F32) * k.astype(F32)[:, :, None, :], axis=-1, keepdims=True) * scale
            m = jnp.maximum(jnp.max(s_cache, axis=-1, keepdims=True), s_self)
            e_cache = jnp.exp(s_cache - m)
            e_self = jnp.exp(s_self - m)
            inv = 1.0 / (jnp.sum(e_cache, axis=-1, keepdims=True) + e_self)
            p_cache = (e_cache * inv).astype(BF16)
            p_self = (e_self * inv).astype(BF16).astype(F32)                          # [B, KV, G, 1]
            attn = jnp.einsum("bkgc,bckd->bkgd", p_cache, v_cache[ia], preferred_element_type=F32)
            attn = attn + p_self * v.astype(F32)[:, :, None, :]
            attn = attn.reshape(batch, q_heads, head_dim) * jax.nn.sigmoid(gate)
            h = h + mm(attn.reshape(batch, q_heads * head_dim), wo[ia])
            ia += 1
        else:
            out, qkv, decay, gk, gv = _gdn_layer_fast(
                a, conv_state[ig], rec_state[ig], w_qkv[ig], w_z[ig], w_b[ig], w_a[ig], conv_taps[ig],
                a_log[ig], dt_bias[ig], o_norm[ig], w_out[ig])
            qkv_rows.append(qkv)
            decays.append(decay)
            gdn_keys.append(gk)
            gdn_vals.append(gv)
            h = h + out
            ig += 1
        f = rms_norm(h, ffn_norm[i])
        h = h + mm(jax.nn.silu(mm(f, w_gate[i])) * mm(f, w_up[i]), w_down[i])
    # All layers' states in one fused pass each: one read of the old state, one write of the new one.
    g_all = jnp.stack(decays)[..., None, None]                                        # [GL, B, NV, 1, 1]
    k_all = jnp.stack(gdn_keys)[..., :, None]                                         # [GL, B, NV, DK, 1]
    v_all = jnp.stack(gdn_vals)[..., None, :]                                         # [GL, B, NV, 1, DV]
    new_rec = g_all * rec_state + k_all * v_all
    new_conv = jnp.concatenate([conv_state[:, :, 1:], jnp.stack(qkv_rows)[:, :, None]], axis=2)
    return rms_norm(h, final_norm), jnp.stack(new_k), jnp.stack(new_v), new_conv, new_rec


def run(x, seq_lens, k_cache, v_cache, conv_state, rec_state, attn_norm, ffn_norm, final_norm,
        q_norm, k_norm, wq, wk, wv, wo, w_qkv, w_z, w_b, w_a, conv_w, a_log, dt_bias, o_norm, w_out,
        w_gate, w_up, w_down):
    impl = _run_ref if x.shape[0] == 1 else _run_fast
    return impl(x, seq_lens, k_cache, v_cache, conv_state, rec_state, attn_norm, ffn_norm, final_norm,
                q_norm, k_norm, wq, wk, wv, wo, w_qkv, w_z, w_b, w_a, conv_w, a_log, dt_bias, o_norm,
                w_out, w_gate, w_up, w_down)

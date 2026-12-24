"""Unrolled hybrid decode with batched attention over interleaved KV heads."""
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


def cache_mask(seq_lens, capacity, kv_heads, group):
    # Flat cache row t * kv_heads + h belongs to KV head h at time t.
    row = jnp.arange(capacity * kv_heads)
    live = row[None, :] < (seq_lens * kv_heads)[:, None]
    if kv_heads == 1:
        return live[:, None, :]
    owner = jnp.arange(kv_heads * group) // group
    matching = owner[:, None] == (row % kv_heads)[None, :]
    return live[:, None, :] & matching[None, :, :]


def interleaved_attention(q, k, v, keys, values, mask):
    batch, heads, dim = q.shape
    group = heads // k.shape[1]
    scale = dim ** -0.5
    q = q.astype(BF16)
    # Trade unused score columns for a single 8-row dot per request, with
    # both cache operands in token order and the context length tile-aligned.
    keys = keys.reshape(batch, -1, dim)
    values = values.reshape(batch, -1, dim)
    scores = jnp.einsum("bhd,btd->bht", q, keys, preferred_element_type=F32)
    scores = jnp.where(mask, scores * scale, -jnp.inf)

    # Include the current token in both reductions, even for an empty cache.
    # Only the small current K/V need to be expanded across the query groups.
    k_now = jnp.repeat(k, group, axis=1).astype(F32)
    v_now = jnp.repeat(v, group, axis=1).astype(F32)
    now = jnp.sum(q.astype(F32) * k_now, axis=-1, keepdims=True) * scale
    peak = jnp.maximum(jnp.max(scores, axis=-1, keepdims=True), now)
    weights = jnp.exp(scores - peak)
    weight_now = jnp.exp(now - peak)
    inv = jax.lax.reciprocal(jnp.sum(weights, axis=-1, keepdims=True) + weight_now)
    p = (weights * inv).astype(BF16)
    p_now = (weight_now * inv).astype(BF16)
    past = jnp.einsum("bht,btd->bhd", p, values, preferred_element_type=F32)
    return past + p_now.astype(F32) * v_now


def gdn_layer(a, conv_state, rec_state, w_qkv, w_z, w_b, w_a, conv_w, a_log, dt_bias, o_norm, w_out):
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


def run(x, seq_lens, k_cache, v_cache, conv_state, rec_state, attn_norm, ffn_norm, final_norm,
        q_norm, k_norm, wq, wk, wv, wo, w_qkv, w_z, w_b, w_a, conv_w, a_log, dt_bias, o_norm, w_out,
        w_gate, w_up, w_down):
    layers = attn_norm.shape[0]
    _, batch, capacity, kv_heads, head_dim = k_cache.shape
    q_heads = wq.shape[2] // (2 * head_dim)
    group = q_heads // kv_heads
    if batch == 1:
        # Retain the baseline path for a single request.
        visible = jnp.arange(capacity)[None, :] < seq_lens[:, None]
        mask = jnp.concatenate([visible, jnp.ones((batch, 1), bool)], axis=1)[:, None, None, :]
    else:
        mask = cache_mask(seq_lens, capacity, kv_heads, group)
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
            if batch == 1:
                keys = jnp.concatenate([k_cache[ia], k[:, None]], axis=1)
                values = jnp.concatenate([v_cache[ia], v[:, None]], axis=1)
                qg = q.astype(BF16).reshape(batch, kv_heads, group, head_dim)
                scores = jnp.einsum("bkgd,bckd->bkgc", qg, keys, preferred_element_type=F32) * head_dim ** -0.5
                p = jax.nn.softmax(jnp.where(mask, scores, -jnp.inf), axis=-1)
                attn = jnp.einsum("bkgc,bckd->bkgd", p.astype(BF16), values, preferred_element_type=F32)
            else:
                attn = interleaved_attention(q, k, v, k_cache[ia], v_cache[ia], mask)
            attn = attn.reshape(batch, q_heads, head_dim) * jax.nn.sigmoid(gate)
            h = h + mm(attn.reshape(batch, q_heads * head_dim), wo[ia])
            ia += 1
        else:
            out, conv, rec = gdn_layer(a, conv_state[ig], rec_state[ig], w_qkv[ig], w_z[ig], w_b[ig],
                                       w_a[ig], conv_w[ig], a_log[ig], dt_bias[ig], o_norm[ig], w_out[ig])
            new_conv.append(conv)
            new_rec.append(rec)
            h = h + out
            ig += 1
        f = rms_norm(h, ffn_norm[i])
        h = h + mm(jax.nn.silu(mm(f, w_gate[i])) * mm(f, w_up[i]), w_down[i])
    return (rms_norm(h, final_norm), jnp.stack(new_k), jnp.stack(new_v),
            jnp.stack(new_conv), jnp.stack(new_rec))

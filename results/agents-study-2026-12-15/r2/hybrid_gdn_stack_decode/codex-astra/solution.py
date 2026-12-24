"""Hybrid decode with batch tiling and interleaved KV attention."""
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


def attention_mask(lengths, capacity, kv_heads, group):
    # Row t * kv_heads + j contains head j of token t.
    row = jnp.arange(capacity * kv_heads)
    live = row[None, :] < (lengths * kv_heads)[:, None]
    head = jnp.arange(kv_heads * group) // group
    match = (row % kv_heads)[None, :] == head[:, None]
    return live[:, None, :] & match[None, :, :]


def interleaved_attention(q, k, v, keys, values, mask):
    """Do both cache dots with all query heads as the matrix row dimension."""
    b, capacity, nh, d = keys.shape
    group = q.shape[1] // nh
    cache_shape = (b, capacity * nh, d)
    q = q.astype(BF16)
    scores = jnp.einsum("bhd,btd->bht", q, keys.reshape(cache_shape), preferred_element_type=F32)
    scores = jnp.where(mask, scores * d ** -0.5, -jnp.inf)

    # The current token participates in both reductions, including on an
    # empty cache. Keep the long dot dimensions a multiple of the MXU size.
    grouped = (b, nh, group, d)
    self_dot = jnp.sum(q.reshape(grouped).astype(F32) * k[:, :, None, :].astype(F32), axis=-1)
    own = self_dot.reshape(b, nh * group, 1) * d ** -0.5
    maximum = jnp.maximum(own, jnp.max(scores, axis=-1, keepdims=True))
    weights = jnp.exp(scores - maximum)
    own_weight = jnp.exp(own - maximum)
    total = jnp.sum(weights, axis=-1, keepdims=True) + own_weight
    p = (weights / total).astype(BF16)
    p_self = (own_weight / total).astype(BF16)
    cached = jnp.einsum("bht,btd->bhd", p, values.reshape(cache_shape), preferred_element_type=F32)
    current = p_self.reshape(b, nh, group, 1).astype(F32) * v[:, :, None, :].astype(F32)
    return cached + current.reshape(q.shape)


def gdn_layer(a, conv_state, rec_state, w_qkv, w_z, w_b, w_a, conv_w, a_log, dt_bias, o_norm, w_out):
    batch = a.shape[0]
    nv, dk, dv = rec_state.shape[1:]
    nkq = (w_qkv.shape[1] - nv * dv) // (2 * dk)
    qkv = mm(a, w_qkv)
    if batch == 1:
        window = jnp.concatenate([conv_state, qkv[:, None]], axis=1)
        act = jax.nn.silu(jnp.einsum("btc,ct->bc", window, conv_w.astype(F32), precision=HIGHEST))
    else:
        # Leave channels contiguous and do the four taps as vector ops.
        w = conv_w.astype(F32).T
        old = conv_state[:, 0] * w[0] + conv_state[:, 1] * w[1]
        recent = conv_state[:, 2] * w[2] + qkv * w[3]
        act = jax.nn.silu(old + recent)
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
    projected = mm(o.reshape(batch, nv * dv), w_out)
    if batch == 1:
        new_conv = window[:, 1:]
    else:
        new_conv = jnp.concatenate([conv_state[:, 1:], qkv[:, None]], axis=1)
    return projected, new_conv, rec_new


def run(x, seq_lens, k_cache, v_cache, conv_state, rec_state, attn_norm, ffn_norm, final_norm,
        q_norm, k_norm, wq, wk, wv, wo, w_qkv, w_z, w_b, w_a, conv_w, a_log, dt_bias, o_norm, w_out,
        w_gate, w_up, w_down):
    layers = attn_norm.shape[0]
    _, batch, capacity, kv_heads, head_dim = k_cache.shape
    q_heads = wq.shape[2] // (2 * head_dim)
    group = q_heads // kv_heads
    if batch == 1:
        visible = jnp.arange(capacity)[None, :] < seq_lens[:, None]
        mask = jnp.concatenate([visible, jnp.ones((batch, 1), bool)], axis=1)[:, None, None, :]
    else:
        # At most 8 MiB per cache operand, leaving room for retiling and
        # prefetches. The same masks apply at every attention layer.
        tile = max(1, (4 * 1024 * 1024) // (capacity * kv_heads * head_dim))
        blocks = []
        for start in range(0, batch, tile):
            s = slice(start, min(start + tile, batch))
            blocks.append((s, attention_mask(seq_lens[s], capacity, kv_heads, group)))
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
                attn = jnp.concatenate([
                    interleaved_attention(q[s], k[s], v[s], k_cache[ia, s], v_cache[ia, s], m)
                    for s, m in blocks
                ], axis=0)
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

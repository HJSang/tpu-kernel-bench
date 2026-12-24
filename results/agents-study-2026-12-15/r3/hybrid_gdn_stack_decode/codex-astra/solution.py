"""Single-token hybrid decode on one TPU core."""
import jax
import jax.numpy as jnp


F32 = jnp.float32
BF16 = jnp.bfloat16
EPS = 1e-6
HIGHEST = jax.lax.Precision.HIGHEST


def rms_norm(x, weight):
    inv = jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + EPS)
    return x * inv * weight


def mm(x, weight):
    return jnp.dot(x.astype(BF16), weight, preferred_element_type=F32)


def gdn(a, conv, state, w_qkv, w_z, w_b, w_a, conv_w, a_log, dt_bias, o_norm, w_out):
    batch, heads, dk, dv = state.shape
    shared = (w_qkv.shape[-1] - heads * dv) // (2 * dk)
    split = 2 * shared * dk

    projected = mm(a, w_qkv)
    window = jnp.concatenate((conv, projected[:, None]), axis=1)
    act = jax.nn.silu(jnp.einsum("btc,ct->bc", window, conv_w.astype(F32),
                                 precision=HIGHEST))

    # Keep the two contiguous blocks of heads together through normalization.
    qk = act[:, :split].reshape(batch, 2, shared, dk)
    qk = qk * jax.lax.rsqrt(jnp.sum(qk * qk, axis=-1, keepdims=True) + EPS)
    qk = qk * jnp.array([dk ** -0.5, 1.0], dtype=F32)[None, :, None, None]
    qk = jnp.repeat(qk, heads // shared, axis=2)
    q, k = qk[:, 0], qk[:, 1]
    v = act[:, split:].reshape(batch, heads, dv)

    beta = jax.nn.sigmoid(mm(a, w_b))
    decay = jnp.exp(-jnp.exp(a_log) * jax.nn.softplus(mm(a, w_a) + dt_bias))

    # One two-row contraction per head streams S once for both lookups.
    reads = jnp.einsum("bmhk,bhkv->bhmv", qk, state, precision=HIGHEST)
    qs, ks = reads[:, :, 0], reads[:, :, 1]
    delta = beta[..., None] * (v - decay[..., None] * ks)
    out = decay[..., None] * qs + jnp.sum(q * k, axis=-1, keepdims=True) * delta
    updated = decay[..., None, None] * state + k[..., :, None] * delta[..., None, :]

    # Flatten the normalized activation so XLA can stream w_z in input layout.
    out = rms_norm(out, o_norm).reshape(batch, heads * dv)
    out = out * jax.nn.silu(mm(a, w_z))
    return mm(out, w_out), window[:, 1:], updated


def project_heads(a, weight, heads):
    # Keep the head reshape off the weight operand. Otherwise TPU XLA can
    # transpose/copy the entire weight to implement a small activation reshape.
    flat = jax.lax.optimization_barrier(mm(a, weight))
    return flat.reshape(a.shape[0], heads, -1)


def rotate(x, cos, sin):
    lo, hi = x[..., :32], x[..., 32:64]
    return jnp.concatenate((lo * cos - hi * sin, hi * cos + lo * sin, x[..., 64:]), -1)


def attention(a, visible, cos, sin, keys, values, q_norm, k_norm, wq, wk, wv, wo):
    batch, _, heads, dim = keys.shape
    queries = wq.shape[-1] // (2 * dim)
    group = queries // heads

    qg = project_heads(a, wq, queries)
    gate = qg[..., dim:]
    q = rotate(rms_norm(qg[..., :dim], q_norm), cos, sin).astype(BF16)
    q = q.reshape(batch, heads, group, dim)
    k = rotate(rms_norm(project_heads(a, wk, heads), k_norm), cos, sin).astype(BF16)
    v = project_heads(a, wv, heads).astype(BF16)

    # Keep both cache contractions aligned. Include the current token in
    # the shared max and sum, even for a zero-length prefix.
    scores = jnp.einsum("bkgd,bckd->bkgc", q, keys, preferred_element_type=F32)
    scores = jnp.where(visible, scores, -jnp.inf)
    own = jnp.sum(q.astype(F32) * k[:, :, None].astype(F32), axis=-1, keepdims=True)
    peak = jnp.maximum(jnp.max(scores, axis=-1, keepdims=True), own)
    scale = dim ** -0.5
    prefix = jnp.exp((scores - peak) * scale)
    current = jnp.exp((own - peak) * scale)
    denom = jnp.sum(prefix, axis=-1, keepdims=True) + current
    p = (prefix / denom).astype(BF16)
    p_self = (current / denom).astype(BF16)
    out = jnp.einsum("bkgc,bckd->bkgd", p, values, preferred_element_type=F32)
    out = out + p_self.astype(F32) * v[:, :, None].astype(F32)
    out = out.reshape(batch, queries, dim) * jax.nn.sigmoid(gate)
    return mm(out.reshape(batch, queries * dim), wo), k, v


def run(x, seq_lens, k_cache, v_cache, conv_state, rec_state, attn_norm, ffn_norm, final_norm,
        q_norm, k_norm, wq, wk, wv, wo, w_qkv, w_z, w_b, w_a, conv_w, a_log, dt_bias, o_norm, w_out,
        w_gate, w_up, w_down):
    visible = (jnp.arange(k_cache.shape[2])[None, :] < seq_lens[:, None])[:, None, None, :]
    inv_freq = 10000000.0 ** (-jnp.arange(32, dtype=F32) / 32.0)
    angle = seq_lens[:, None, None].astype(F32) * inv_freq[None, None, :]
    cos, sin = jnp.cos(angle), jnp.sin(angle)

    h = x.astype(F32)
    new_k, new_v, new_conv, new_rec = [], [], [], []
    for i in range(attn_norm.shape[0]):
        a = rms_norm(h, attn_norm[i])
        if i % 4 == 3:
            j = i // 4
            mixed, k, v = attention(a, visible, cos, sin, k_cache[j], v_cache[j],
                                    q_norm[j], k_norm[j], wq[j], wk[j], wv[j], wo[j])
            new_k.append(k)
            new_v.append(v)
        else:
            j = i - i // 4
            mixed, conv, rec = gdn(a, conv_state[j], rec_state[j], w_qkv[j], w_z[j],
                                   w_b[j], w_a[j], conv_w[j], a_log[j], dt_bias[j],
                                   o_norm[j], w_out[j])
            new_conv.append(conv)
            new_rec.append(rec)
        h = h + mixed
        f = rms_norm(h, ffn_norm[i])
        h = h + mm(jax.nn.silu(mm(f, w_gate[i])) * mm(f, w_up[i]), w_down[i])

    return (rms_norm(h, final_norm), jnp.stack(new_k), jnp.stack(new_v),
            jnp.stack(new_conv), jnp.stack(new_rec))

"""Float64 NumPy oracle for one decode token through a hybrid stack: every 4th layer is full attention,
the others are Gated DeltaNet (GDN) with a width-4 causal conv; every layer has a SwiGLU MLP.

Rounds to bf16 only where the contract says (operands of weight matmuls, new K/V rows, attention
probabilities); the GDN recurrence is float64.
"""
import ml_dtypes
import numpy as np

EPS = 1e-6
ROPE_THETA = 10000000.0
ROPE_DIM = 64  # Qwen3.5 partial_rotary_factor 0.25 of head_dim 256: only the first 64 dims rotate
ATTENTION_EVERY = 4  # layer i is full attention when i % 4 == 3


def bf16(x):
    return np.asarray(x, dtype=np.float64).astype(ml_dtypes.bfloat16).astype(np.float64)


def f64(x):
    return np.asarray(x, dtype=np.float64)


def rms_norm(x, weight):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + EPS) * weight


def l2_norm(x):
    return x / np.sqrt(np.sum(x * x, axis=-1, keepdims=True) + EPS)


def silu(x):
    return x / (1.0 + np.exp(-x))


def rope(x, positions):
    half = ROPE_DIM // 2
    inv_freq = ROPE_THETA ** (-np.arange(half, dtype=np.float64) * 2.0 / ROPE_DIM)
    angle = positions[:, None, None].astype(np.float64) * inv_freq[None, None, :]
    cos, sin = np.cos(angle), np.sin(angle)
    x1, x2, rest = x[..., :half], x[..., half:ROPE_DIM], x[..., ROPE_DIM:]
    return np.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin, rest], axis=-1)


def gdn_layer(a, conv_state, rec_state, w_qkv, w_z, w_b, w_a, conv_w, a_log, dt_bias, o_norm, w_out):
    """a: [B, H] bf16-valued; conv_state [B, 3, C]; rec_state [B, NV, DK, DV]. Returns (out, conv', rec')."""
    batch = a.shape[0]
    nv, dk, dv = rec_state.shape[1:]
    nkq = (w_qkv.shape[1] - nv * dv) // (2 * dk)
    qkv = a @ f64(w_qkv)                                                   # [B, C]
    window = np.concatenate([f64(conv_state), qkv[:, None]], axis=1)       # [B, 4, C], oldest first
    act = silu(np.einsum("btc,ct->bc", window, f64(conv_w)))
    q = np.repeat(act[:, :nkq * dk].reshape(batch, nkq, dk), nv // nkq, axis=1)
    k = np.repeat(act[:, nkq * dk:2 * nkq * dk].reshape(batch, nkq, dk), nv // nkq, axis=1)
    v = act[:, 2 * nkq * dk:].reshape(batch, nv, dv)
    q = l2_norm(q) * dk ** -0.5
    k = l2_norm(k)
    beta = 1.0 / (1.0 + np.exp(-(a @ f64(w_b))))                           # [B, NV]
    decay = np.exp(-np.exp(f64(a_log)) * np.logaddexp(0.0, a @ f64(w_a) + f64(dt_bias)))
    s = f64(rec_state)
    v_new = beta[..., None] * (v - decay[..., None] * np.einsum("bhk,bhkv->bhv", k, s))
    out = decay[..., None] * np.einsum("bhk,bhkv->bhv", q, s) + np.sum(q * k, -1)[..., None] * v_new
    rec_new = decay[..., None, None] * s + k[..., :, None] * v_new[..., None, :]
    z = (a @ f64(w_z)).reshape(batch, nv, dv)
    o = rms_norm(out, f64(o_norm)) * silu(z)
    return bf16(o.reshape(batch, nv * dv)) @ f64(w_out), window[:, 1:], rec_new


def run(x, seq_lens, k_cache, v_cache, conv_state, rec_state, attn_norm, ffn_norm, final_norm,
        q_norm, k_norm, wq, wk, wv, wo, w_qkv, w_z, w_b, w_a, conv_w, a_log, dt_bias, o_norm, w_out,
        w_gate, w_up, w_down):
    layers = attn_norm.shape[0]
    _, batch, _, kv_heads, head_dim = k_cache.shape
    q_heads = wq.shape[2] // (2 * head_dim)
    group = q_heads // kv_heads
    seq_lens = np.asarray(seq_lens, dtype=np.int64)
    h = f64(x)
    new_k = np.empty(k_cache.shape[:2] + k_cache.shape[3:])
    new_v = np.empty_like(new_k)
    new_conv = f64(conv_state).copy()
    new_rec = f64(rec_state).copy()
    ia = ig = 0
    for i in range(layers):
        a = bf16(rms_norm(h, f64(attn_norm[i])))
        if i % ATTENTION_EVERY == ATTENTION_EVERY - 1:
            qg = (a @ f64(wq[ia])).reshape(batch, q_heads, 2 * head_dim)  # per head: [query | gate]
            q = rope(rms_norm(qg[..., :head_dim], f64(q_norm[ia])), seq_lens)
            gate = qg[..., head_dim:]
            k = (a @ f64(wk[ia])).reshape(batch, kv_heads, head_dim)
            k = bf16(rope(rms_norm(k, f64(k_norm[ia])), seq_lens))
            v = bf16((a @ f64(wv[ia])).reshape(batch, kv_heads, head_dim))
            new_k[ia], new_v[ia] = k, v
            attn = np.empty((batch, q_heads, head_dim))
            for b in range(batch):
                n = int(seq_lens[b])
                keys = np.concatenate([f64(k_cache[ia, b, :n]), k[b][None]], axis=0)
                values = np.concatenate([f64(v_cache[ia, b, :n]), v[b][None]], axis=0)
                for hq in range(q_heads):
                    scores = keys[:, hq // group] @ bf16(q[b, hq]) * head_dim ** -0.5
                    p = np.exp(scores - scores.max())
                    attn[b, hq] = bf16(p / p.sum()) @ values[:, hq // group]
            attn = attn / (1.0 + np.exp(-gate))
            h = h + bf16(attn.reshape(batch, q_heads * head_dim)) @ f64(wo[ia])
            ia += 1
        else:
            out, new_conv[ig], new_rec[ig] = gdn_layer(
                a, conv_state[ig], rec_state[ig], w_qkv[ig], w_z[ig], w_b[ig], w_a[ig], conv_w[ig],
                a_log[ig], dt_bias[ig], o_norm[ig], w_out[ig])
            h = h + out
            ig += 1
        f = bf16(rms_norm(h, f64(ffn_norm[i])))
        gate, up = f @ f64(w_gate[i]), f @ f64(w_up[i])
        h = h + bf16(silu(gate) * up) @ f64(w_down[i])
    return rms_norm(h, f64(final_norm)), new_k, new_v, new_conv, new_rec

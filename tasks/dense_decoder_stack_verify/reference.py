"""Float64 NumPy oracle for speculative verification: Q new rows per request through a dense decoder
stack, then the LM head and a greedy argmax.

Activations are float32 in the contract, so the only rounding reproduced here is bf16 on the new K/V
rows. A row whose top-2 logits are within TIE_GAP gets a NaN token (not compared by the harness).
"""
import ml_dtypes
import numpy as np

EPS = 1e-5
ROPE_THETA = 500000.0
TIE_GAP = 2e-4


def bf16(x):
    return np.asarray(x, dtype=np.float64).astype(ml_dtypes.bfloat16).astype(np.float64)


def f64(x):
    return np.asarray(x, dtype=np.float64)


def rms_norm(x, weight):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + EPS) * weight


def rope(x, positions):
    """Rotate-half RoPE. x: [..., heads, D]; positions broadcast against x's leading dims."""
    half = x.shape[-1] // 2
    inv_freq = ROPE_THETA ** (-np.arange(half, dtype=np.float64) * 2.0 / x.shape[-1])
    angle = positions[..., None, None].astype(np.float64) * inv_freq
    cos, sin = np.cos(angle), np.sin(angle)
    x1, x2 = x[..., :half], x[..., half:]
    return np.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)


def greedy(logits):
    """argmax with the lowest id on ties; NaN where the top two are within TIE_GAP."""
    ids = np.argsort(-logits, axis=-1, kind="stable")
    top = np.take_along_axis(logits, ids[..., :2], axis=-1)
    tokens = ids[..., 0].astype(np.float64)
    tokens[top[..., 0] - top[..., 1] < TIE_GAP] = np.nan
    return tokens


def run(x, seq_lens, k_cache, v_cache, attn_norm, ffn_norm, final_norm,
        wq, wk, wv, wo, w_gate, w_up, w_down, lm_head):
    layers, batch, _, kv_heads, head_dim = k_cache.shape
    rows = x.shape[1]
    q_heads = wq.shape[2] // head_dim
    group = q_heads // kv_heads
    seq_lens = np.asarray(seq_lens, dtype=np.int64)
    positions = seq_lens[:, None] + np.arange(rows)[None, :]                    # [B, Q]
    h = f64(x)                                                                   # [B, Q, H]
    new_k = np.empty((layers, batch, rows, kv_heads, head_dim))
    new_v = np.empty((layers, batch, rows, kv_heads, head_dim))

    for l in range(layers):
        a = rms_norm(h, f64(attn_norm[l]))
        q = rope((a @ f64(wq[l])).reshape(batch, rows, q_heads, head_dim), positions)
        k = bf16(rope((a @ f64(wk[l])).reshape(batch, rows, kv_heads, head_dim), positions))
        v = bf16((a @ f64(wv[l])).reshape(batch, rows, kv_heads, head_dim))
        new_k[l], new_v[l] = k, v

        attn = np.empty((batch, rows, q_heads, head_dim))
        for b in range(batch):
            n = int(seq_lens[b])
            for t in range(rows):  # row t sees the cached prefix and new rows 0..t
                keys = np.concatenate([f64(k_cache[l, b, :n]), k[b, :t + 1]], axis=0)
                values = np.concatenate([f64(v_cache[l, b, :n]), v[b, :t + 1]], axis=0)
                for hq in range(q_heads):
                    kv = hq // group
                    scores = keys[:, kv] @ q[b, t, hq] * head_dim ** -0.5
                    p = np.exp(scores - scores.max())
                    attn[b, t, hq] = (p / p.sum()) @ values[:, kv]
        h = h + attn.reshape(batch, rows, q_heads * head_dim) @ f64(wo[l])

        f = rms_norm(h, f64(ffn_norm[l]))
        gate, up = f @ f64(w_gate[l]), f @ f64(w_up[l])
        h = h + (gate / (1.0 + np.exp(-gate)) * up) @ f64(w_down[l])

    hidden = rms_norm(h, f64(final_norm))
    tokens = greedy(hidden @ f64(lm_head))
    return hidden, tokens, new_k, new_v

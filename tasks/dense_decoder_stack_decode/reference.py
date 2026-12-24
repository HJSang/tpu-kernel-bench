"""Float64 NumPy oracle for one decode token through a dense decoder stack.

It rounds to bf16 at exactly the points the contract names (matmul operands, new K/V rows, attention
probabilities); everything else is float64, so only accumulation order separates it from a correct
implementation.
"""
import ml_dtypes
import numpy as np

EPS = 1e-5
ROPE_THETA = 500000.0


def bf16(x):
    return np.asarray(x, dtype=np.float64).astype(ml_dtypes.bfloat16).astype(np.float64)


def f64(x):
    return np.asarray(x, dtype=np.float64)


def rms_norm(x, weight):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + EPS) * weight


def rope(x, positions):
    """Rotate-half RoPE. x: [B, heads, D]; positions: [B]."""
    half = x.shape[-1] // 2
    inv_freq = ROPE_THETA ** (-np.arange(half, dtype=np.float64) * 2.0 / x.shape[-1])
    angle = positions[:, None, None].astype(np.float64) * inv_freq[None, None, :]
    cos, sin = np.cos(angle), np.sin(angle)
    x1, x2 = x[..., :half], x[..., half:]
    return np.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)


def run(x, seq_lens, k_cache, v_cache, attn_norm, ffn_norm, final_norm,
        wq, wk, wv, wo, w_gate, w_up, w_down):
    layers, batch, _, kv_heads, head_dim = k_cache.shape
    q_heads = wq.shape[2] // head_dim
    group = q_heads // kv_heads
    seq_lens = np.asarray(seq_lens, dtype=np.int64)
    h = f64(x)
    new_k = np.empty((layers, batch, kv_heads, head_dim))
    new_v = np.empty((layers, batch, kv_heads, head_dim))

    for l in range(layers):
        a = bf16(rms_norm(h, f64(attn_norm[l])))
        q = rope((a @ f64(wq[l])).reshape(batch, q_heads, head_dim), seq_lens)
        k = bf16(rope((a @ f64(wk[l])).reshape(batch, kv_heads, head_dim), seq_lens))
        v = bf16((a @ f64(wv[l])).reshape(batch, kv_heads, head_dim))
        new_k[l], new_v[l] = k, v

        attn = np.empty((batch, q_heads, head_dim))
        for b in range(batch):
            n = int(seq_lens[b])
            keys = np.concatenate([f64(k_cache[l, b, :n]), k[b][None]], axis=0)   # [n+1, KVH, D]
            values = np.concatenate([f64(v_cache[l, b, :n]), v[b][None]], axis=0)
            for hq in range(q_heads):
                kv = hq // group
                scores = keys[:, kv] @ bf16(q[b, hq]) * head_dim ** -0.5
                p = np.exp(scores - scores.max())
                attn[b, hq] = bf16(p / p.sum()) @ values[:, kv]
        h = h + bf16(attn.reshape(batch, q_heads * head_dim)) @ f64(wo[l])

        f = bf16(rms_norm(h, f64(ffn_norm[l])))
        gate, up = f @ f64(w_gate[l]), f @ f64(w_up[l])
        h = h + bf16(gate / (1.0 + np.exp(-gate)) * up) @ f64(w_down[l])

    return rms_norm(h, f64(final_norm)), new_k, new_v

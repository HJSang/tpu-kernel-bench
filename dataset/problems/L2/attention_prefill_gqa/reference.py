"""Float64 HF eager GQA oracle; head and query-block loops bound score-memory."""
import ml_dtypes
import numpy as np

SCALE = 128.0 ** -0.5
BF16_MIN = float(ml_dtypes.finfo(ml_dtypes.bfloat16).min)


def bf16(x):
    return np.asarray(x, np.float64).astype(ml_dtypes.bfloat16).astype(np.float64)


def f64(x):
    return np.asarray(x, np.float64)


def softmax(scores):
    scores = scores.astype(np.float32)
    scores = scores - np.max(scores, axis=-1, keepdims=True)
    p = np.exp(scores)
    p = p / np.sum(p, axis=-1, keepdims=True, dtype=np.float32)
    return bf16(p)


def attention(q, k, v, causal=True, round_robin=False, scale=SCALE):
    q, k, v = f64(q), f64(k), f64(v)
    batch, tokens, heads, _ = q.shape
    kv_heads = k.shape[2]
    groups = heads // kv_heads
    out = np.empty_like(q)
    for h in range(heads):
        kv = h % kv_heads if round_robin else h // groups
        for b in range(batch):
            for start in range(0, tokens, 128):
                stop = min(start + 128, tokens)
                scores = bf16(q[b, start:stop, h, :] @ k[b, :, kv, :].T)
                scores = bf16(scores * scale)
                if causal:
                    allowed = np.arange(tokens)[None, :] <= np.arange(start, stop)[:, None]
                    scores = np.where(allowed, scores, BF16_MIN)
                p = softmax(scores)
                out[b, start:stop, h, :] = bf16(p @ v[b, :, kv, :])
    return out


def run(q, k, v):
    return attention(q, k, v)

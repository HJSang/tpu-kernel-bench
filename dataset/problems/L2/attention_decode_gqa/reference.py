"""Float64 HF eager decode-GQA oracle over valid contiguous cache prefixes."""
import ml_dtypes
import numpy as np

SCALE = 128.0 ** -0.5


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


def attention(q, k_cache, v_cache, seq_lens, full_capacity=False, off_by_one=False, round_robin=False):
    q = f64(q)
    batch, heads, _ = q.shape
    kv_heads = k_cache.shape[2]
    groups = heads // kv_heads
    out = np.empty_like(q)
    for b in range(batch):
        length = k_cache.shape[1] if full_capacity else int(seq_lens[b])
        if off_by_one:
            length = max(length - 1, 1)
        for h in range(heads):
            kv = h % kv_heads if round_robin else h // groups
            kh = f64(k_cache[b, :length, kv, :])
            vh = f64(v_cache[b, :length, kv, :])
            scores = bf16(q[b, h, :] @ kh.T)
            p = softmax(bf16(scores * SCALE))
            out[b, h, :] = bf16(p @ vh)
    return out


def run(q, k_cache, v_cache, seq_lens):
    return attention(q, k_cache, v_cache, seq_lens)

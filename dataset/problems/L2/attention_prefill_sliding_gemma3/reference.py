"""Float64 oracle for HF Gemma3 eager sliding-window GQA attention, with HF bf16 roundings."""
import ml_dtypes
import numpy as np

SCALE = 168 ** -0.5
WINDOW = 1024


def bf16(x):
    return np.asarray(x, np.float64).astype(ml_dtypes.bfloat16).astype(np.float64)


def attention(q, k, v, scale=SCALE, window=WINDOW):
    batch, tokens, q_heads, _ = q.shape
    group = q_heads // k.shape[2]
    out = np.empty(q.shape, dtype=np.float64)
    keys = np.arange(tokens)
    for b in range(batch):
        for h in range(q_heads):
            kh = np.asarray(k[b, :, h // group, :], np.float64)
            vh = np.asarray(v[b, :, h // group, :], np.float64)
            for start in range(0, tokens, 128):
                stop = min(start + 128, tokens)
                queries = np.arange(start, stop)
                qh = np.asarray(q[b, start:stop, h, :], np.float64)
                scores = bf16(bf16(qh @ kh.T) * scale)
                allowed = (keys[None, :] <= queries[:, None]) & (keys[None, :] > queries[:, None] - window)
                scores = np.where(allowed, scores, ml_dtypes.finfo(ml_dtypes.bfloat16).min)
                probs = np.exp(scores - scores.max(axis=-1, keepdims=True))
                probs = bf16(probs / probs.sum(axis=-1, keepdims=True))
                out[b, start:stop, h, :] = bf16(probs @ vh)
    return out


def run(q, k, v):
    return attention(q, k, v)

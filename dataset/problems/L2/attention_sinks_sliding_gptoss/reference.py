"""Float64 blocked oracle for gpt-oss sliding attention with denominator-only sinks."""
import ml_dtypes
import numpy as np

WINDOW = 128
SCALE = 0.125


def bf16(x):
    return np.asarray(x, np.float64).astype(ml_dtypes.bfloat16).astype(np.float64)


def f64(x):
    return np.asarray(x, np.float64)


def attention(q, k, v, sinks, window=WINDOW, use_sinks=True, sink_numerator=False):
    batch, tokens, heads, _ = q.shape
    group = heads // k.shape[2]
    out = np.empty((batch, heads, tokens, q.shape[-1]), dtype=np.float64)
    for b in range(batch):
        for h in range(heads):
            for q0 in range(0, tokens, 128):
                q1 = min(q0 + 128, tokens)
                k0 = max(0, q0 - window + 1)
                keys = f64(k[b, k0:q1, h // group])
                scores = bf16(f64(q[b, q0:q1, h]) @ keys.T * SCALE)
                qi = np.arange(q0, q1)[:, None]
                ki = np.arange(k0, q1)[None, :]
                scores = np.where((ki <= qi) & (ki > qi - window), scores, -np.inf)
                if use_sinks:
                    sink = np.full((q1 - q0, 1), f64(sinks[h]))
                    logits = np.concatenate((scores, sink), axis=-1)
                else:
                    logits = scores
                probs = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
                probs /= np.sum(probs, axis=-1, keepdims=True)
                if use_sinks:
                    if sink_numerator:
                        probs = probs[:, :-1] + probs[:, -1:]
                    else:
                        probs = probs[:, :-1]
                probs = bf16(probs)
                out[b, h, q0:q1] = bf16(probs @ f64(v[b, k0:q1, h // group]))
    return out


def run(q, k, v, sinks):
    return attention(q, k, v, sinks).transpose(0, 2, 1, 3)

"""Float64 oracle for Qwen3.5's stateful depthwise causal convolution and SiLU."""
import ml_dtypes
import numpy as np


def bf16(x):
    return np.asarray(x, np.float64).astype(ml_dtypes.bfloat16).astype(np.float64)


def f64(x):
    return np.asarray(x, np.float64)


def silu(x):
    return x / (1.0 + np.exp(-x))


def _conv(x, conv_state, weight, use_state=True, flip_kernel=False):
    x = f64(x)
    history = f64(conv_state) if use_state else np.zeros_like(f64(conv_state))
    raw = bf16(np.concatenate([history, x], axis=1))
    w = f64(weight)
    if flip_kernel:
        w = w[:, ::-1]
    batch, tokens, channels = x.shape
    out = np.empty_like(x)
    for b in range(batch):  # bound temporaries for the long, wide workloads
        acc = np.zeros((tokens, channels), np.float64)
        for r in range(4):
            acc += raw[b, r:r + tokens] * w[None, :, r]
        out[b] = bf16(silu(bf16(acc)))
    return out, raw[:, -3:]


def run(x, conv_state, weight):
    return _conv(x, conv_state, weight)

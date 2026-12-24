"""Float64 oracle for Qwen3_5RMSNorm: float32 semantics, then one cast after the (1+w) product."""
import ml_dtypes
import numpy as np

EPS = 1e-6


def bf16(x):
    return np.asarray(x, np.float64).astype(ml_dtypes.bfloat16).astype(np.float64)


def norm(x, eps=EPS, center=False):
    x = np.asarray(x, np.float64)
    if center:
        x = x - np.mean(x, axis=-1, keepdims=True)
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)


def run(x, weight):
    return bf16(norm(x) * (1.0 + np.asarray(weight, np.float64)))

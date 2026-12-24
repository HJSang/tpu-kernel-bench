"""Float64 oracle for HF Gemma3RMSNorm, including its single final bf16 rounding."""
import ml_dtypes
import numpy as np

EPS = 1e-6


def bf16(x):
    return np.asarray(x, np.float64).astype(ml_dtypes.bfloat16).astype(np.float64)


def run(x, weight):
    x = np.asarray(x, np.float64)
    normed = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + EPS)
    return bf16(normed * (1.0 + np.asarray(weight, np.float64)))

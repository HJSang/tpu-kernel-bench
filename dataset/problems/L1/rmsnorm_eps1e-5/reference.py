"""Float64 oracle for Hugging Face LlamaRMSNorm, with HF's bf16 roundings."""
import ml_dtypes
import numpy as np

EPS = 1e-5


def bf16(x):
    return np.asarray(x, np.float64).astype(ml_dtypes.bfloat16).astype(np.float64)


def run(x, weight):
    x = np.asarray(x, np.float64)
    normed = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + EPS)
    return bf16(np.asarray(weight, np.float64) * bf16(normed))  # HF casts back before the weight

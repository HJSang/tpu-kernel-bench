"""Float64 oracle for Hugging Face Qwen3RMSNorm / DeepseekV3RMSNorm, with HF's bf16 roundings."""
import ml_dtypes
import numpy as np

EPS = 1e-6


def bf16(x):
    return np.asarray(x, np.float64).astype(ml_dtypes.bfloat16).astype(np.float64)


def run(x, weight):
    x = np.asarray(x, np.float64)
    normed = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + EPS)
    return bf16(np.asarray(weight, np.float64) * bf16(normed))  # HF casts back to bf16 before the weight

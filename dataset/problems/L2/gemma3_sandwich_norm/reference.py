"""Float64 oracle for Gemma3's post-attention norm, residual add, and pre-FFN norm."""
import ml_dtypes
import numpy as np

EPS = 1e-6


def bf16(x):
    return np.asarray(x, np.float64).astype(ml_dtypes.bfloat16).astype(np.float64)


def rmsnorm(x, weight):
    x = np.asarray(x, np.float64)
    normed = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + EPS)
    return bf16(normed * (1.0 + np.asarray(weight, np.float64)))


def run(attn_out, residual, post_attention_weight, pre_feedforward_weight):
    post = rmsnorm(attn_out, post_attention_weight)
    h = bf16(np.asarray(residual, np.float64) + post)
    return h, rmsnorm(h, pre_feedforward_weight)

"""Float64 oracle for a bf16 residual update followed by HF LlamaRMSNorm."""
import ml_dtypes
import numpy as np

EPS = 1e-5


def bf16(x):
    return np.asarray(x, np.float64).astype(ml_dtypes.bfloat16).astype(np.float64)


def f64(x):
    return np.asarray(x, np.float64)


def add(residual, x):
    return bf16(f64(residual) + f64(x))


def rms(h, weight, one_plus=False):
    h = f64(h)
    normed = h / np.sqrt(np.mean(h * h, axis=-1, keepdims=True) + EPS)
    scale = f64(weight) + (1.0 if one_plus else 0.0)
    return bf16(scale * bf16(normed))


def run(residual, x, weight):
    h = add(residual, x)
    return rms(h, weight), h

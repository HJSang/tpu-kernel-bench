"""Float64 oracle for Qwen3 QKV, per-head RMSNorm and split-half RoPE, with HF roundings."""
import ml_dtypes
import numpy as np

EPS = 1e-6
THETA = 1000000.0


def bf16(x):
    return np.asarray(x, np.float64).astype(ml_dtypes.bfloat16).astype(np.float64)


def f64(x):
    return np.asarray(x, np.float64)


def mm(x, w):
    return bf16(f64(x) @ f64(w))


def rmsnorm(x, weight):
    xf = f64(x)
    normed = xf / np.sqrt(np.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return bf16(f64(weight) * bf16(normed))


def rope_tables(positions, dim):
    exponent = np.arange(0, dim, 2, dtype=np.float32) / np.float32(dim)
    inv_freq = np.reciprocal(np.power(np.float32(THETA), exponent)).astype(np.float32)
    freqs = np.asarray(positions, np.float32)[:, None] * inv_freq
    angles = np.concatenate([freqs, freqs], axis=-1)
    return bf16(np.cos(angles)), bf16(np.sin(angles))


def apply_rope(x, cos, sin):
    dim = x.shape[-1]
    rotated = np.concatenate([-x[..., dim // 2:], x[..., :dim // 2]], axis=-1)
    cos, sin = cos[:, None, :], sin[:, None, :]
    return bf16(bf16(x * cos) + bf16(rotated * sin))


def run(x, wq, wk, wv, q_norm, k_norm, positions):
    tokens, dim = x.shape[0], q_norm.shape[0]
    q = mm(x, wq).reshape(tokens, -1, dim)
    k = mm(x, wk).reshape(tokens, -1, dim)
    v = mm(x, wv).reshape(tokens, -1, dim)
    q, k = rmsnorm(q, q_norm), rmsnorm(k, k_norm)
    cos, sin = rope_tables(positions, dim)
    return apply_rope(q, cos, sin), apply_rope(k, cos, sin), v

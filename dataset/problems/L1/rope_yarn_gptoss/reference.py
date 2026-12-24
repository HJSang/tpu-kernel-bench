"""Float64 oracle for gpt-oss YaRN RoPE, including HF's float32 frequencies and bf16 cos/sin."""
import math

import ml_dtypes
import numpy as np

THETA = 150000.0
FACTOR = 32.0
ORIGINAL = 4096
ATTENTION_FACTOR = 1.0 + 0.1 * math.log(FACTOR)


def bf16(x):
    return np.asarray(x, np.float64).astype(ml_dtypes.bfloat16).astype(np.float64)


def f64(x):
    return np.asarray(x, np.float64)


def yarn_inv_freq():
    j = np.arange(32, dtype=np.float32)
    p = (np.float32(THETA) ** (2 * j / np.float32(64))).astype(np.float32)

    def correction(n):
        return 64 * math.log(ORIGINAL / (n * 2 * math.pi)) / (2 * math.log(THETA))

    lo, hi = max(correction(32), 0), min(correction(1), 63)
    ramp = np.clip((j - np.float32(lo)) / np.float32(hi - lo), 0, 1).astype(np.float32)
    inv = (1 - ramp) / p + ramp / (np.float32(FACTOR) * p)
    return inv.astype(np.float32)


INV_FREQ = yarn_inv_freq()


def apply(q, k, positions, inv_freq=INV_FREQ, attention_factor=ATTENTION_FACTOR):
    phase = (np.asarray(positions, np.float32)[:, None] * inv_freq[None, :]).astype(np.float32)
    cos = bf16((np.cos(phase) * np.float32(attention_factor)).astype(np.float32))[:, None, :]
    sin = bf16((np.sin(phase) * np.float32(attention_factor)).astype(np.float32))[:, None, :]

    def rotate(x):
        x = f64(x)
        first, second = x[..., :32], x[..., 32:]
        first_out = bf16(bf16(first * cos) - bf16(second * sin))
        second_out = bf16(bf16(second * cos) + bf16(first * sin))
        return np.concatenate((first_out, second_out), axis=-1)

    return rotate(q), rotate(k)


def run(q, k, positions):
    return apply(q, k, positions)

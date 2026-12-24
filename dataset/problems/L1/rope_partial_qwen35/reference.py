"""Float64 oracle for Qwen3.5 text-only partial RoPE, including HF's float32 tables and bf16 roundings."""
import ml_dtypes
import numpy as np

THETA = 10000000.0
ROTARY_DIM = 64


def bf16(x):
    return np.asarray(x, np.float64).astype(ml_dtypes.bfloat16).astype(np.float64)


def apply(q, k, positions, theta=THETA, rotary_dim=ROTARY_DIM, interleaved=False):
    q, k = np.asarray(q, np.float64), np.asarray(k, np.float64)
    exponent = np.arange(0, rotary_dim, 2, dtype=np.float32) / np.float32(rotary_dim)
    inv_freq = (np.float32(1.0) / np.float32(theta) ** exponent).astype(np.float32)
    angles = (np.asarray(positions, np.float32)[:, None, None] * inv_freq[None, None, :]).astype(np.float32)
    cos, sin = bf16(np.cos(angles)), bf16(np.sin(angles))

    def rope(x):
        if interleaved:
            x1, x2 = x[..., 0:rotary_dim:2], x[..., 1:rotary_dim:2]
            rot = np.empty_like(x[..., :rotary_dim])
            rot[..., 0::2] = bf16(bf16(x1 * cos) - bf16(x2 * sin))
            rot[..., 1::2] = bf16(bf16(x2 * cos) + bf16(x1 * sin))
        else:
            half = rotary_dim // 2
            x1, x2 = x[..., :half], x[..., half:rotary_dim]
            rot = np.concatenate([
                bf16(bf16(x1 * cos) - bf16(x2 * sin)),
                bf16(bf16(x2 * cos) + bf16(x1 * sin)),
            ], axis=-1)
        return np.concatenate([rot, x[..., rotary_dim:]], axis=-1)

    return rope(q), rope(k)


def run(q, k, positions):
    return apply(q, k, positions)

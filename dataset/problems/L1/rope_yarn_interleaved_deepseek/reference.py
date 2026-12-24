"""Float64 oracle for DeepSeek-V3 interleaved YaRN RoPE, including HF's float32 frequencies and bf16 casts."""
import ml_dtypes
import numpy as np

THETA = 10000.0
FACTOR = 40.0
ORIGINAL_CONTEXT = 4096.0
BETA_FAST = 32.0
BETA_SLOW = 1.0


def bf16(x):
    return np.asarray(x, np.float64).astype(ml_dtypes.bfloat16).astype(np.float64)


def _correction(rotations):
    return 64.0 * np.log(ORIGINAL_CONTEXT / (rotations * 2.0 * np.pi)) / (2.0 * np.log(THETA))


def inverse_freq(dim, mode="yarn"):
    j = np.arange(dim // 2, dtype=np.float32)
    pos_freqs = np.power(np.float32(THETA), 2.0 * j / np.float32(dim)).astype(np.float32)
    if mode == "unscaled":
        return (1.0 / pos_freqs).astype(np.float32)
    if mode == "linear_only":
        return (1.0 / (np.float32(FACTOR) * pos_freqs)).astype(np.float32)
    low = max(np.floor(_correction(BETA_FAST)), 0.0)
    high = min(np.ceil(_correction(BETA_SLOW)), dim - 1.0)
    ramp = np.clip((j - np.float32(low)) / np.float32(high - low), 0.0, 1.0).astype(np.float32)
    extrapolation = (1.0 / pos_freqs).astype(np.float32)
    interpolation = (1.0 / (np.float32(FACTOR) * pos_freqs)).astype(np.float32)
    return (interpolation * ramp + extrapolation * (1.0 - ramp)).astype(np.float32)


def _interleaved(x, cos, sin):
    a, b = np.asarray(x, np.float64)[..., 0::2], np.asarray(x, np.float64)[..., 1::2]
    first = bf16(bf16(a * cos) - bf16(b * sin))
    second = bf16(bf16(b * cos) + bf16(a * sin))
    return bf16(np.concatenate([first, second], axis=-1))


def _rotate_half(x, cos, sin):
    x = np.asarray(x, np.float64)
    half = x.shape[-1] // 2
    cos = np.concatenate([cos, cos], axis=-1)
    sin = np.concatenate([sin, sin], axis=-1)
    rotated = np.concatenate([-x[..., half:], x[..., :half]], axis=-1)
    return bf16(bf16(x * cos) + bf16(rotated * sin))


def _run(q_pe, k_pe, positions, mode="yarn", layout="interleaved"):
    inv = inverse_freq(q_pe.shape[-1], mode)
    angle = (np.asarray(positions, np.float32)[:, None] * inv[None, :]).astype(np.float32)
    cos, sin = bf16(np.cos(angle)), bf16(np.sin(angle))
    rotate = _interleaved if layout == "interleaved" else _rotate_half
    return rotate(q_pe, cos[:, None, :], sin[:, None, :]), rotate(k_pe, cos, sin)


def run(q_pe, k_pe, positions):
    return _run(q_pe, k_pe, positions)

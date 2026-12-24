"""Float64 oracle for HF Llama-3 RoPE, including float32 tables and bf16 roundings."""
import ml_dtypes
import numpy as np

THETA = 500000.0
FACTOR = 8.0
LOW_FREQ_FACTOR = 1.0
HIGH_FREQ_FACTOR = 4.0
ORIGINAL_MAX_POSITION = 8192.0


def bf16(x):
    return np.asarray(x, np.float64).astype(ml_dtypes.bfloat16).astype(np.float64)


def inverse_frequencies(dim=128, theta=THETA, scaled=True):
    exponent = np.arange(0, dim, 2, dtype=np.float32) / dim
    inv0 = np.float32(1.0) / (np.asarray(theta, np.float32) ** exponent)
    if not scaled:
        return inv0
    wavelength = np.float32(2 * np.pi) / inv0
    low_wavelen = ORIGINAL_MAX_POSITION / LOW_FREQ_FACTOR
    high_wavelen = ORIGINAL_MAX_POSITION / HIGH_FREQ_FACTOR
    scaled_low = np.where(wavelength > low_wavelen, inv0 / FACTOR, inv0)
    smooth = (ORIGINAL_MAX_POSITION / wavelength - LOW_FREQ_FACTOR) / (HIGH_FREQ_FACTOR - LOW_FREQ_FACTOR)
    smoothed = (1 - smooth) * scaled_low / FACTOR + smooth * scaled_low
    medium = (wavelength >= high_wavelen) & (wavelength <= low_wavelen)
    return np.where(medium, smoothed, scaled_low).astype(np.float32)


def cos_sin(positions, theta=THETA, scaled=True):
    freqs = positions.astype(np.float32)[:, None] * inverse_frequencies(theta=theta, scaled=scaled)[None, :]
    angles = np.concatenate((freqs, freqs), axis=-1)
    return bf16(np.cos(angles)), bf16(np.sin(angles))


def rotate_half(x):
    half = x.shape[-1] // 2
    return np.concatenate((-x[..., half:], x[..., :half]), axis=-1)


def apply(q, k, positions, theta=THETA, scaled=True):
    cos, sin = cos_sin(positions, theta, scaled)
    cos, sin = cos[:, None, :], sin[:, None, :]

    def rotate(x):
        x = bf16(x)
        return bf16(bf16(x * cos) + bf16(rotate_half(x) * sin))

    return rotate(q), rotate(k)


def run(q, k, positions):
    return apply(q, k, positions)

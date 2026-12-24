"""Plausible RoPE mistakes; each must fail every correctness-only workload."""
import numpy as np


def no_attention_factor(ref, q, k, positions):
    return ref.apply(q, k, positions, attention_factor=1.0)


def interleaved_layout(ref, q, k, positions):
    phase = (np.asarray(positions, np.float32)[:, None] * ref.INV_FREQ[None, :]).astype(np.float32)
    cos = ref.bf16((np.cos(phase) * np.float32(ref.ATTENTION_FACTOR)).astype(np.float32))[:, None, :]
    sin = ref.bf16((np.sin(phase) * np.float32(ref.ATTENTION_FACTOR)).astype(np.float32))[:, None, :]

    def rotate(x):
        even, odd = ref.f64(x)[..., ::2], ref.f64(x)[..., 1::2]
        rotated = np.stack((even * cos - odd * sin, odd * cos + even * sin), axis=-1)
        return ref.bf16(rotated.reshape(x.shape))

    return rotate(q), rotate(k)


def no_yarn(ref, q, k, positions):
    j = np.arange(32, dtype=np.float32)
    inv_freq = 1 / (np.float32(ref.THETA) ** (2 * j / np.float32(64)))
    return ref.apply(q, k, positions, inv_freq=inv_freq, attention_factor=1.0)


MUTANTS = [no_attention_factor, interleaved_layout, no_yarn]

"""Plausible RoPE mistakes; `ref` is reference.py."""
import numpy as np


def no_llama3_scaling(ref, q, k, positions):
    return ref.apply(q, k, positions, scaled=False)


def theta_10000(ref, q, k, positions):
    return ref.apply(q, k, positions, theta=10000.0)


def interleaved_pairs(ref, q, k, positions):
    cos, sin = ref.cos_sin(positions)
    cos, sin = cos[:, :64], sin[:, :64]

    def rotate(x):
        x = ref.bf16(x)
        even, odd = x[..., 0::2], x[..., 1::2]
        out = np.empty_like(x)
        out[..., 0::2] = ref.bf16(ref.bf16(even * cos[:, None]) - ref.bf16(odd * sin[:, None]))
        out[..., 1::2] = ref.bf16(ref.bf16(odd * cos[:, None]) + ref.bf16(even * sin[:, None]))
        return out

    return rotate(q), rotate(k)


def round_only_after_sum(ref, q, k, positions):
    cos, sin = ref.cos_sin(positions)

    def rotate(x):
        x = ref.bf16(x)
        return ref.bf16(x * cos[:, None] + ref.rotate_half(x) * sin[:, None])

    return rotate(q), rotate(k)


MUTANTS = [no_llama3_scaling, interleaved_pairs, theta_10000, round_only_after_sum]

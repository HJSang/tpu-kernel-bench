"""Plausible mistakes; each must fail on at least one correctness workload. `ref` is reference.py."""
import numpy as np


def _linear(ref, w, x, bias):
    return ref.bf16(ref.bf16(np.asarray(x, np.float64) @ w.T) + np.asarray(bias, np.float64))


def nibbles_swapped(ref, x, w_blocks, w_scales, bias):
    b = np.asarray(w_blocks)
    return _linear(ref, ref.dequantize(((b & 0x0F) << 4) | (b >> 4), w_scales), x, bias)


def scale_bias_128(ref, x, w_blocks, w_scales, bias):
    return _linear(ref, ref.dequantize(w_blocks, np.asarray(w_scales, np.int32) - 1), x, bias)


def no_bias(ref, x, w_blocks, w_scales, bias):
    return _linear(ref, ref.dequantize(w_blocks, w_scales), x, np.zeros_like(np.asarray(bias, np.float64)))


def groups_along_outputs(ref, x, w_blocks, w_scales, bias):
    """Scales applied per output row and group index swapped (a layout misread)."""
    w = ref.dequantize(w_blocks, w_scales)
    perm = np.roll(np.arange(w.shape[1]).reshape(-1, 32), 1, axis=0).reshape(-1)
    return _linear(ref, w[:, perm], x, bias)


MUTANTS = [nibbles_swapped, scale_bias_128, no_bias, groups_along_outputs]

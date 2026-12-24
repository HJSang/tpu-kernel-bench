"""Plausible convolution-state and tap-order mistakes. `ref` is reference.py."""
import numpy as np


def ignore_conv_state(ref, x, conv_state, weight):
    return ref._conv(x, conv_state, weight, use_state=False)


def cache_post_silu(ref, x, conv_state, weight):
    out, _ = ref._conv(x, conv_state, weight)
    history = np.concatenate([ref.bf16(conv_state), out], axis=1)
    return out, history[:, -3:]


def flip_kernel(ref, x, conv_state, weight):
    return ref._conv(x, conv_state, weight, flip_kernel=True)


MUTANTS = [ignore_conv_state, cache_post_silu, flip_kernel]

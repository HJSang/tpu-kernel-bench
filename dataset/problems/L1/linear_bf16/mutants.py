"""Plausible reduction/layout mistakes that preserve the output shape. `ref` is reference.py."""
import numpy as np


def drop_last_reduction_block(ref, x, w):
    return ref.linear(x[:, :-128], w[:-128, :])


def rolled_weight_rows(ref, x, w):
    return ref.linear(x, np.roll(w, 1, axis=0))


MUTANTS = [drop_last_reduction_block, rolled_weight_rows]

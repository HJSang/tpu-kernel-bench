"""Contiguous grouped matrix multiplication in float64 numpy, independent of JAX."""
import numpy as np


def run(lhs, rhs, group_sizes):
    lhs = lhs.astype(np.float64)
    rhs = rhs.astype(np.float64)
    out = np.empty((lhs.shape[0], rhs.shape[2]), dtype=np.float64)
    start = 0
    for group_id, size in enumerate(group_sizes):
        end = start + int(size)
        out[start:end] = lhs[start:end] @ rhs[group_id]
        start = end
    if start != lhs.shape[0]:
        raise ValueError("group_sizes must sum to lhs.shape[0]")
    return out

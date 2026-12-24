"""Plausible mistakes; each must fail every correctness workload. `ref` is reference.py."""
import numpy as np


def no_scale(ref, embedding, ids):
    return ref.bf16(np.asarray(embedding[ids], np.float64))


def projection_width_scale(ref, embedding, ids):
    return ref.bf16(np.asarray(embedding[ids], np.float64) * 64.0)  # sqrt(32 * 128), not sqrt(5376)


def ids_off_by_one(ref, embedding, ids):
    return ref.bf16(np.asarray(embedding[ids + 1], np.float64) * ref.SCALE)


MUTANTS = [no_scale, projection_width_scale, ids_off_by_one]

"""Plausible mistakes; each must fail the check on every correctness workload. `ref` is reference.py."""
import numpy as np


def _norm(ref, x, eps):
    x = np.asarray(x, np.float64)
    return x / np.sqrt(np.mean(x * x, -1, keepdims=True) + eps)


def wrong_eps(ref, x, weight):
    return ref.bf16(np.asarray(weight, np.float64) * ref.bf16(_norm(ref, x, 1.0)))


def one_plus_weight(ref, x, weight):  # the Gemma form
    return ref.bf16((1.0 + np.asarray(weight, np.float64)) * ref.bf16(_norm(ref, x, ref.EPS)))


def layernorm_centering(ref, x, weight):
    x = np.asarray(x, np.float64)
    return ref.bf16(np.asarray(weight, np.float64) * ref.bf16(_norm(ref, x - x.mean(-1, keepdims=True), ref.EPS)))


MUTANTS = [wrong_eps, one_plus_weight, layernorm_centering]

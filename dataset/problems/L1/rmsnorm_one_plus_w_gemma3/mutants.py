"""Plausible mistakes; each must fail every correctness workload. `ref` is reference.py."""
import numpy as np


def _norm(x, eps):
    x = np.asarray(x, np.float64)
    return x / np.sqrt(np.mean(x * x, -1, keepdims=True) + eps)


def no_one_plus_weight(ref, x, weight):
    return ref.bf16(_norm(x, ref.EPS) * np.asarray(weight, np.float64))


def wrong_eps(ref, x, weight):
    return ref.bf16(_norm(x, 1.0) * (1.0 + np.asarray(weight, np.float64)))


def layernorm_centering(ref, x, weight):
    x = np.asarray(x, np.float64)
    centered = x - x.mean(-1, keepdims=True)
    return ref.bf16(_norm(centered, ref.EPS) * (1.0 + np.asarray(weight, np.float64)))


MUTANTS = [no_one_plus_weight, wrong_eps, layernorm_centering]

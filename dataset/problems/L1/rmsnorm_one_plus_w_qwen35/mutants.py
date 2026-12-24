"""Plausible RMSNorm mistakes; an early-bf16-rounding mutant is omitted because it fits the tolerance."""
import numpy as np


def weight_without_one(ref, x, weight):
    return ref.bf16(ref.norm(x) * np.asarray(weight, np.float64))


def wrong_epsilon(ref, x, weight):
    return ref.bf16(ref.norm(x, eps=1.0) * (1.0 + np.asarray(weight, np.float64)))


def layernorm_centering(ref, x, weight):
    return ref.bf16(ref.norm(x, center=True) * (1.0 + np.asarray(weight, np.float64)))


MUTANTS = [weight_without_one, wrong_epsilon, layernorm_centering]

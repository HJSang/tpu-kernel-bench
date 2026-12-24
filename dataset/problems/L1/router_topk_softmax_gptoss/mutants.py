"""Plausible router mistakes; each must fail every correctness-only workload."""
import numpy as np


def softmax_over_all_experts(ref, x, w, b):
    return ref.run(x, w, b, all_expert_softmax=True)


def missing_bias(ref, x, w, b):
    return ref.run(x, w, np.zeros_like(b))


MUTANTS = [softmax_over_all_experts, missing_bias]

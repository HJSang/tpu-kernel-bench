"""Plausible MoE mistakes; each must fail every correctness-only workload."""
import numpy as np


def missing_expert_biases(ref, x, w_router, b_router, w_gate_up, b_gate_up, w_down, b_down):
    return ref.run(x, w_router, b_router, w_gate_up, np.zeros_like(b_gate_up),
                   w_down, np.zeros_like(b_down))


def contiguous_gate_up_halves(ref, x, w_router, b_router, w_gate_up, b_gate_up, w_down, b_down):
    return ref.run(x, w_router, b_router, w_gate_up, b_gate_up, w_down, b_down,
                   layout="halves")


def softmax_over_all_experts(ref, x, w_router, b_router, w_gate_up, b_gate_up, w_down, b_down):
    return ref.run(x, w_router, b_router, w_gate_up, b_gate_up, w_down, b_down,
                   all_expert_softmax=True)


MUTANTS = [missing_expert_biases, contiguous_gate_up_halves, softmax_over_all_experts]

"""Plausible mistakes; each must fail the check on every correctness workload. `ref` is reference.py."""
import numpy as np


def activation_on_up(ref, x, w_gate, w_up, w_down):
    x = ref.f64(x)
    gate, up = ref.bf16(x @ ref.f64(w_gate)), ref.bf16(x @ ref.f64(w_up))
    return ref.bf16(ref.bf16(ref.silu(up) * gate) @ ref.f64(w_down))


def gelu_instead_of_silu(ref, x, w_gate, w_up, w_down):
    x = ref.f64(x)
    gate, up = ref.bf16(x @ ref.f64(w_gate)), ref.bf16(x @ ref.f64(w_up))
    gelu = 0.5 * gate * (1 + np.tanh(np.sqrt(2 / np.pi) * (gate + 0.044715 * gate ** 3)))
    return ref.bf16(ref.bf16(gelu * up) @ ref.f64(w_down))


def no_up_projection(ref, x, w_gate, w_up, w_down):
    x = ref.f64(x)
    return ref.bf16(ref.bf16(ref.silu(ref.bf16(x @ ref.f64(w_gate)))) @ ref.f64(w_down))


MUTANTS = [activation_on_up, gelu_instead_of_silu, no_up_projection]

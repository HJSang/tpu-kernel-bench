"""Plausible mistakes; each must fail every correctness workload. `ref` is reference.py."""
import numpy as np


def up_first(ref, gate_up):
    i = gate_up.shape[1] // 2
    return ref.run(np.concatenate([gate_up[:, i:], gate_up[:, :i]], axis=1))


def gelu_instead_of_silu(ref, gate_up):
    i = gate_up.shape[1] // 2
    gate, up = ref.f64(gate_up[:, :i]), ref.f64(gate_up[:, i:])
    gelu = 0.5 * gate * (1 + np.tanh(np.sqrt(2 / np.pi) * (gate + 0.044715 * gate ** 3)))
    return ref.bf16(ref.bf16(gelu) * up)


MUTANTS = [up_first, gelu_instead_of_silu]

"""Plausible mistakes; each must fail every correctness workload. `ref` is reference.py."""
import numpy as np


def _split(gate_up):
    return np.split(np.asarray(gate_up, np.float64), 2, axis=-1)


def up_first(ref, gate_up):
    gate, up = _split(gate_up)
    return ref.bf16(ref.bf16(ref.gelu(up)) * gate)


def silu_instead_of_gelu(ref, gate_up):
    gate, up = _split(gate_up)
    silu = gate / (1.0 + np.exp(-gate))
    return ref.bf16(ref.bf16(silu) * up)


def missing_up_product(ref, gate_up):
    gate, _ = _split(gate_up)
    return ref.bf16(ref.gelu(gate))


MUTANTS = [up_first, silu_instead_of_gelu, missing_up_product]

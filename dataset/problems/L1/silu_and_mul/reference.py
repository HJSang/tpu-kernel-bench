"""Float64 oracle for the packed SwiGLU elementwise op, with HF's bf16 roundings."""
import ml_dtypes
import numpy as np


def bf16(x):
    return np.asarray(x, np.float64).astype(ml_dtypes.bfloat16).astype(np.float64)


def f64(x):
    return np.asarray(x, np.float64)


def silu(x):
    return x / (1.0 + np.exp(-x))


def run(gate_up):
    i = gate_up.shape[1] // 2
    gate, up = f64(gate_up[:, :i]), f64(gate_up[:, i:])
    return bf16(bf16(silu(gate)) * up)

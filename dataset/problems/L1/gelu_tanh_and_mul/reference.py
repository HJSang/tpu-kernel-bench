"""Float64 oracle for HF GELUTanh(gate) * up, with bf16 activation and product."""
import ml_dtypes
import numpy as np

INTERMEDIATE = 21504


def bf16(x):
    return np.asarray(x, np.float64).astype(ml_dtypes.bfloat16).astype(np.float64)


def gelu(x):
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x ** 3)))


def run(gate_up):
    gate, up = np.split(np.asarray(gate_up, np.float64), 2, axis=-1)
    return bf16(bf16(gelu(gate)) * up)

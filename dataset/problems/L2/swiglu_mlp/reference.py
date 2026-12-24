"""Float64 oracle for HF LlamaMLP / Qwen3MLP: down(silu(gate(x)) * up(x)), with HF's bf16 roundings
after each Linear and each elementwise op. Weights are stored [in, out]."""
import ml_dtypes
import numpy as np


def bf16(x):
    return np.asarray(x, np.float64).astype(ml_dtypes.bfloat16).astype(np.float64)


def f64(x):
    return np.asarray(x, np.float64)


def silu(x):
    return x / (1.0 + np.exp(-x))


def run(x, w_gate, w_up, w_down):
    x = f64(x)
    gate, up = bf16(x @ f64(w_gate)), bf16(x @ f64(w_up))
    return bf16(bf16(bf16(silu(gate)) * up) @ f64(w_down))

"""Float64 oracle for Qwen3MoeExperts, including HF's bf16 roundings and expert-order accumulation."""
import ml_dtypes
import numpy as np


def bf16(x):
    return np.asarray(x, np.float64).astype(ml_dtypes.bfloat16).astype(np.float64)


def f64(x):
    return np.asarray(x, np.float64)


def silu(x):
    return x / (1.0 + np.exp(-x))


def run(x, topk_ids, topk_weights, w_gate_up, w_down, _swap_gate_up=False, _use_weights=True):
    x = f64(x)
    ids = np.asarray(topk_ids, np.int64)
    weights = f64(topk_weights)
    out = np.zeros_like(x)
    for expert in np.unique(ids):
        rows, slots = np.nonzero(ids == expert)
        gu = bf16(x[rows] @ f64(w_gate_up[expert]))
        gate, up = np.split(gu, 2, axis=-1)
        if _swap_gate_up:
            gate, up = up, gate
        hidden = bf16(bf16(silu(gate)) * up)
        y = bf16(hidden @ f64(w_down[expert]))
        contribution = bf16(y * (weights[rows, slots, None] if _use_weights else 1.0))
        out[rows] = bf16(out[rows] + contribution)
    return out

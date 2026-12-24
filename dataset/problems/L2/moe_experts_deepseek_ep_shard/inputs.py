"""Unit-scale activations, fan-in-scaled weights generated per expert, and sparse unique local routes."""
import ml_dtypes
import numpy as np


def make_inputs(axes, rng):
    tokens = axes["tokens"]

    def normal(shape, std):
        return (rng.standard_normal(shape, dtype=np.float32) * np.float32(std)).astype("bfloat16")

    def expert_normal(shape, std):
        # Avoid a second 1.9 GB float32 copy of a complete routed weight tensor.
        out = np.empty(shape, dtype=ml_dtypes.bfloat16)
        for expert in range(shape[0]):
            out[expert] = normal(shape[1:], std)
        return out

    local_ids = np.empty((tokens, 8), dtype=np.int32)
    valid = rng.random((tokens, 8), dtype=np.float32) < 0.125
    valid[0, 0] = True
    valid[-1, -1] = False
    for token in range(tokens):
        ids = rng.permutation(32)[:8].astype(np.int32)
        local_ids[token] = np.where(valid[token], ids, -1)
    weights = rng.random((tokens, 8), dtype=np.float32)
    weights = (2.5 * weights / weights.sum(axis=1, keepdims=True)).astype(np.float32)
    return {
        "x": normal((tokens, 7168), 1.0),
        "local_ids": local_ids,
        "weights": weights,
        "w_gate": expert_normal((32, 7168, 2048), 7168 ** -0.5),
        "w_up": expert_normal((32, 7168, 2048), 7168 ** -0.5),
        "w_down": expert_normal((32, 2048, 7168), 2048 ** -0.5),
        "w_shared_gate": normal((7168, 2048), 7168 ** -0.5),
        "w_shared_up": normal((7168, 2048), 7168 ** -0.5),
        "w_shared_down": normal((2048, 7168), 2048 ** -0.5),
    }

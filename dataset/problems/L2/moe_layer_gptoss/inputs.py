"""Unit activations and fan-in-scaled weights; expert generation is chunked to bound host memory."""
import numpy as np


def normal(shape, std, rng):
    if len(shape) != 3:
        return (rng.standard_normal(shape, dtype=np.float32) * np.float32(std)).astype("bfloat16")
    out = np.empty(shape, dtype="bfloat16")
    for expert in range(shape[0]):
        out[expert] = (rng.standard_normal(shape[1:], dtype=np.float32)
                       * np.float32(std)).astype("bfloat16")
    return out


def make_inputs(axes, rng):
    t, h, experts = axes["tokens"], 2880, 32
    return {
        "x": normal((t, h), 1.0, rng),
        "w_router": normal((h, experts), h ** -0.5, rng),
        "b_router": normal((experts,), 1.0, rng),
        "w_gate_up": normal((experts, h, 2 * h), h ** -0.5, rng),
        "b_gate_up": normal((experts, 2 * h), 1.0, rng),
        "w_down": normal((experts, h, h), h ** -0.5, rng),
        "b_down": normal((experts, h), 1.0, rng),
    }

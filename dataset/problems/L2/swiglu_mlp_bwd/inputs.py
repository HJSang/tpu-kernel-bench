"""Unit-scale activations/upstream gradients and fan-in-scaled MLP weights."""
import numpy as np


def make_inputs(axes, rng):
    t, h, i = axes["tokens"], axes["hidden"], axes["intermediate"]

    def normal(shape, std=1.0):
        return (rng.standard_normal(shape, dtype=np.float32) * np.float32(std)).astype("bfloat16")

    return {
        "x": normal((t, h)),
        "w_gate": normal((h, i), h ** -0.5),
        "w_up": normal((h, i), h ** -0.5),
        "w_down": normal((i, h), i ** -0.5),
        "dy": normal((t, h)),
    }

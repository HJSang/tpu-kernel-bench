"""Activations ~N(0, 1); weights ~N(0, 1/fan_in) so every intermediate stays near unit scale."""
import numpy as np


def make_inputs(axes, rng):
    t, h, i = axes["tokens"], axes["hidden"], axes["intermediate"]

    def normal(shape, std):
        return (rng.standard_normal(shape, dtype=np.float32) * np.float32(std)).astype("bfloat16")

    return {"x": normal((t, h), 1.0), "w_gate": normal((h, i), h ** -0.5),
            "w_up": normal((h, i), h ** -0.5), "w_down": normal((i, h), i ** -0.5)}

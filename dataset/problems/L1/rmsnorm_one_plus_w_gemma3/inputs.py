"""Unit-scale activations and Gemma norm weights near zero (so 1 + weight is near one)."""
import numpy as np


def make_inputs(axes, rng):
    shape = (axes["rows"], axes["hidden"])
    x = rng.standard_normal(shape, dtype=np.float32).astype("bfloat16")
    weight = (0.1 * rng.standard_normal(axes["hidden"], dtype=np.float32)).astype("bfloat16")
    return {"x": x, "weight": weight}

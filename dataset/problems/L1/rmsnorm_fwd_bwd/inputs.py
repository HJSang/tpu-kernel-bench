"""Unit-scale activations/upstream gradients and norm weights near one."""
import numpy as np


def make_inputs(axes, rng):
    rows, hidden = axes["rows"], axes["hidden"]
    return {
        "x": rng.standard_normal((rows, hidden), dtype=np.float32).astype("bfloat16"),
        "weight": (1.0 + 0.02 * rng.standard_normal(hidden, dtype=np.float32)).astype("bfloat16"),
        "dy": rng.standard_normal((rows, hidden), dtype=np.float32).astype("bfloat16"),
    }

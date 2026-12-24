"""Unit activations and zero-centered norm weights near zero, as required by Qwen3.5's 1+w parameterization."""
import numpy as np


def make_inputs(axes, rng):
    return {
        "x": rng.standard_normal((axes["rows"], 5120), dtype=np.float32).astype("bfloat16"),
        "weight": (0.1 * rng.standard_normal(5120, dtype=np.float32)).astype("bfloat16"),
    }

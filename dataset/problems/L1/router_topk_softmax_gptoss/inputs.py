"""Unit activations, fan-in-scaled router weight, and a visible router bias."""
import numpy as np


def make_inputs(axes, rng):
    t, h = axes["tokens"], 2880
    return {
        "x": rng.standard_normal((t, h), dtype=np.float32).astype("bfloat16"),
        "w": (rng.standard_normal((h, 32), dtype=np.float32) * np.float32(h ** -0.5)).astype("bfloat16"),
        "b": rng.standard_normal(32, dtype=np.float32).astype("bfloat16"),
    }

"""Unit-scale raw activations and nonzero BF16-valued history stored in the float32 cache."""
import numpy as np


def make_inputs(axes, rng):
    batch, tokens = axes["batch"], axes["tokens"]

    def normal(shape, std=1.0):
        return (rng.standard_normal(shape, dtype=np.float32) * np.float32(std)).astype("bfloat16")

    return {
        "x": normal((batch, tokens, 10240)),
        "conv_state": normal((batch, 3, 10240)).astype(np.float32),
        "weight": normal((10240, 4), 0.5),
    }

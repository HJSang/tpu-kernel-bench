"""Unit-scale activations and independent Gemma norm weights near zero."""
import numpy as np


def make_inputs(axes, rng):
    shape = (axes["tokens"], axes["hidden"])

    def normal(shape, std=1.0):
        return (rng.standard_normal(shape, dtype=np.float32) * np.float32(std)).astype("bfloat16")

    return {"attn_out": normal(shape), "residual": normal(shape),
            "post_attention_weight": normal((axes["hidden"],), 0.1),
            "pre_feedforward_weight": normal((axes["hidden"],), 0.1)}

"""Inputs with unit-variance logits, rather than saturated random logits."""

import numpy as np


def make_inputs(axes, rng):
    b, h, v = axes["batch"], axes["hidden"], axes["vocab"]
    logit_scale = axes.get("logit_scale", 1.0)
    x = logit_scale * rng.standard_normal((b, h), dtype=np.float32)
    w = rng.standard_normal((h, v), dtype=np.float32) / np.sqrt(h)
    labels = rng.integers(0, v, size=(b,), dtype=np.int32)
    return {
        "x": x.astype("bfloat16"),
        "labels": labels,
        "w": w.astype("bfloat16"),
    }

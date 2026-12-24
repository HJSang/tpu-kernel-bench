"""Unit-scale activations and fan-in-scaled weights, generated in blocks to bound temporary memory."""
import numpy as np


def make_inputs(axes, rng):
    rows, fan_in, fan_out = axes["rows"], axes["in_features"], axes["out_features"]
    x = rng.standard_normal((rows, fan_in), dtype=np.float32).astype("bfloat16")
    w = np.empty((fan_in, fan_out), dtype="bfloat16")
    scale = np.float32(fan_in ** -0.5)
    for start in range(0, fan_out, 512):
        stop = min(start + 512, fan_out)
        w[:, start:stop] = (rng.standard_normal((fan_in, stop - start), dtype=np.float32) * scale).astype("bfloat16")
    return {"x": x, "w": w}

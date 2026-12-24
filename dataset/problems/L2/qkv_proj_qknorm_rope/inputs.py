"""Unit-scale projections, norm weights near one, and valid Qwen3 positions."""
import numpy as np


def make_inputs(axes, rng):
    t, h = axes["tokens"], axes["hidden"]
    q_width, kv_width, d = axes["q_width"], axes["kv_width"], axes["head_dim"]

    def normal(shape, std=1.0):
        return (rng.standard_normal(shape, dtype=np.float32) * np.float32(std)).astype("bfloat16")

    positions = np.arange(t, dtype=np.int32)
    if t == 64:
        positions = (40000 - np.arange(t - 1, -1, -1, dtype=np.int32)).astype(np.int32)
    return {
        "x": normal((t, h)),
        "wq": normal((h, q_width), h ** -0.5),
        "wk": normal((h, kv_width), h ** -0.5),
        "wv": normal((h, kv_width), h ** -0.5),
        "q_norm": (1.0 + 0.02 * rng.standard_normal(d, dtype=np.float32)).astype("bfloat16"),
        "k_norm": (1.0 + 0.02 * rng.standard_normal(d, dtype=np.float32)).astype("bfloat16"),
        "positions": positions,
    }

"""Unit-scale Q/K; sequential prefill/decode positions and long odd-case positions."""
import numpy as np


def make_inputs(axes, rng):
    t = axes["tokens"]
    if t == 8192:
        positions = np.arange(t, dtype=np.int32)
    elif t == 64:
        positions = np.arange(131000 - t + 1, 131001, dtype=np.int32)
    else:
        positions = rng.integers(4097, 131001, size=t, dtype=np.int32)
    return {
        "q": rng.standard_normal((t, 64, 64), dtype=np.float32).astype("bfloat16"),
        "k": rng.standard_normal((t, 8, 64), dtype=np.float32).astype("bfloat16"),
        "positions": positions,
    }

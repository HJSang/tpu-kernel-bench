"""Normal Q/K and valid Llama positions, including the long-context decode regime."""
import numpy as np


def make_inputs(axes, rng):
    t = axes["tokens"]
    if t == 8192:
        positions = np.arange(t, dtype=np.int32)
    elif t == 64:
        positions = np.arange(131000 - t + 1, 131001, dtype=np.int32)
    else:
        positions = np.arange(t, dtype=np.int32)
        positions[-5:] = [8191, 8192, 8193, 65536, 131000]
    return {
        "q": rng.standard_normal((t, 32, 128), dtype=np.float32).astype("bfloat16"),
        "k": rng.standard_normal((t, 8, 128), dtype=np.float32).astype("bfloat16"),
        "positions": positions,
    }

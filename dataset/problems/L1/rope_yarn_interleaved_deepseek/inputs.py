"""Unit-scale rotary activations and positions covering both original and extended contexts."""
import numpy as np


def make_inputs(axes, rng):
    tokens = axes["tokens"]
    q_pe = rng.standard_normal((tokens, 128, 64), dtype=np.float32).astype("bfloat16")
    k_pe = rng.standard_normal((tokens, 64), dtype=np.float32).astype("bfloat16")
    if tokens == 8192:
        positions = np.arange(tokens, dtype=np.int32)
    elif tokens == 64:
        positions = np.linspace(0, 160000, tokens, dtype=np.int32)
    else:
        positions = (5000 + 1103 * np.arange(tokens, dtype=np.int32)) % 160001
        positions[-1] = 160000
    return {"q_pe": q_pe, "k_pe": k_pe, "positions": positions}

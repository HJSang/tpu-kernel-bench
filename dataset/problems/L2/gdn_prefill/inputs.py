"""Valid GDN gates: beta in (0,1), negative log decays, and a live nonzero initial state."""
import numpy as np


def make_inputs(axes, rng):
    batch, tokens = axes["batch"], axes["tokens"]
    return {
        "q": rng.standard_normal((batch, tokens, 16, 128), dtype=np.float32).astype("bfloat16"),
        "k": rng.standard_normal((batch, tokens, 16, 128), dtype=np.float32).astype("bfloat16"),
        "v": rng.standard_normal((batch, tokens, 48, 128), dtype=np.float32).astype("bfloat16"),
        "beta": rng.uniform(0.1, 0.9, size=(batch, tokens, 48)).astype("bfloat16").astype(np.float32),  # HF: sigmoid(b) in bf16
        "g": (-rng.uniform(0.2, 1.0, size=(batch, tokens, 48))).astype(np.float32),
        "initial_state": (0.05 * rng.standard_normal((batch, 48, 128, 128), dtype=np.float32)).astype(np.float32),
    }

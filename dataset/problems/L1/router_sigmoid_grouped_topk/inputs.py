"""Float32 router logits and a nontrivial correction bias."""
import numpy as np


def make_inputs(axes, rng):
    tokens = axes["tokens"]
    return {
        "logits": rng.standard_normal((tokens, 256), dtype=np.float32),
        "e_score_correction_bias": (0.25 * rng.standard_normal(256, dtype=np.float32)).astype(np.float32),
    }

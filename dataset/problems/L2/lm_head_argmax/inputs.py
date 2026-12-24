"""Unit-scale hidden states and fan-in-scaled LM weights, generated in bounded-memory chunks."""
import numpy as np


def make_inputs(axes, rng):
    b, h, v = axes["batch"], axes["hidden_size"], axes["vocab"]
    hidden = rng.standard_normal((b, h), dtype=np.float32).astype("bfloat16")
    lm_head = np.empty((h, v), dtype="bfloat16")
    for start in range(0, v, 4096):
        end = min(start + 4096, v)
        chunk = rng.standard_normal((h, end - start), dtype=np.float32) * np.float32(h ** -0.5)
        lm_head[:, start:end] = chunk.astype("bfloat16")
    return {"hidden": hidden, "lm_head": lm_head}

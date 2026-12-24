"""Unit-scale post-RoPE Q/K/V and nonzero bf16 learned sinks."""
import numpy as np


def make_inputs(axes, rng):
    b, t = axes["batch"], axes["tokens"]
    h, kv = axes["q_heads"], axes["kv_heads"]
    return {
        "q": rng.standard_normal((b, t, h, 64), dtype=np.float32).astype("bfloat16"),
        "k": rng.standard_normal((b, t, kv, 64), dtype=np.float32).astype("bfloat16"),
        "v": rng.standard_normal((b, t, kv, 64), dtype=np.float32).astype("bfloat16"),
        "sinks": rng.standard_normal(h, dtype=np.float32).astype("bfloat16"),  # bf16 in the checkpoint
    }

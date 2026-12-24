"""Standard-normal Q/K and valid arbitrary text positions, so zero and near-zero angles do not hide mistakes."""
import numpy as np


def make_inputs(axes, rng):
    tokens = axes["tokens"]
    return {
        "q": rng.standard_normal((tokens, 24, 256), dtype=np.float32).astype("bfloat16"),
        "k": rng.standard_normal((tokens, 4, 256), dtype=np.float32).astype("bfloat16"),
        "positions": rng.integers(1, 262144, size=(tokens,), dtype=np.int32),
    }

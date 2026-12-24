"""Standard normals (the harness default), or, for workloads naming a `fixture`, rows of real Qwen3-4B
activations and the real norm weight from dataset/fixtures/qwen3_4b.npz (captured by
validation/capture_activations.py: the residual stream carries channels up to ~770x its rms)."""
import pathlib

import ml_dtypes
import numpy as np

FIXTURES = pathlib.Path(__file__).resolve().parents[3] / "fixtures"


def real(key):
    with np.load(FIXTURES / "qwen3_4b.npz") as f:
        return f[key].view(ml_dtypes.bfloat16)


def make_inputs(axes, rng):
    if "fixture" not in axes:
        return {name: rng.standard_normal(shape, dtype=np.float32).astype("bfloat16")
                for name, shape in (("x", (axes["rows"], axes["hidden"])), ("weight", (axes["hidden"],)))}
    x, w = real(axes["fixture"]), real(axes["weight_fixture"])
    start = int(rng.integers(0, len(x) - axes["rows"] + 1))  # a different window of real rows per input set
    return {"x": np.ascontiguousarray(x[start:start + axes["rows"]]), "weight": np.ascontiguousarray(w)}

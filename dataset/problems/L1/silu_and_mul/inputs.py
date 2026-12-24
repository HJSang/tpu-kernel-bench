"""Standard normals (the harness default), or, for workloads naming a `fixture`, rows of real Qwen3-4B
layer-18 gate/up projections (gate first, then up) from dataset/fixtures/qwen3_4b.npz."""
import pathlib

import ml_dtypes
import numpy as np

FIXTURES = pathlib.Path(__file__).resolve().parents[3] / "fixtures"


def make_inputs(axes, rng):
    if "fixture" not in axes:
        return {"gate_up": rng.standard_normal((axes["tokens"], axes["packed_intermediate"]),
                                               dtype=np.float32).astype("bfloat16")}
    with np.load(FIXTURES / "qwen3_4b.npz") as f:
        rows = f[axes["fixture"]].view(ml_dtypes.bfloat16)
    start = int(rng.integers(0, len(rows) - axes["tokens"] + 1))
    return {"gate_up": np.ascontiguousarray(rows[start:start + axes["tokens"]])}

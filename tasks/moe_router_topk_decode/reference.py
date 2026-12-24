"""Independent float64 NumPy oracle for biased sigmoid router top-k."""

import ml_dtypes
import numpy as np

EPS = 1e-20
ROUTED_SCALE = 2.5


def _top_k(experts):
    if experts == 896:
        return 16
    if experts == 288:
        return 8
    raise ValueError(f"unsupported static expert count: {experts}")


def run(logits, bias):
    if logits.dtype != np.dtype(ml_dtypes.bfloat16):
        raise ValueError("this task's logits must be BF16")
    values = np.asarray(logits, dtype=np.float64)
    scores = 1.0 / (1.0 + np.exp(-values))
    # The router contract includes the BF16 rounding of the sigmoid result.
    scores = scores.astype(ml_dtypes.bfloat16).astype(np.float64)
    bias = np.asarray(bias, dtype=np.float64)
    choice = scores + bias[None, :]
    k = _top_k(logits.shape[1])

    # Stable descending sort implements (choice descending, expert ascending).
    ids = np.argsort(-choice, axis=-1, kind="stable")[:, :k]
    weights = np.take_along_axis(scores, ids, axis=-1)
    weights = weights / (weights.sum(axis=-1, keepdims=True) + EPS)
    weights = weights * ROUTED_SCALE
    return weights, ids.astype(np.int32)

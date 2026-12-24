"""Float64 oracle for Qwen3MoeTopKRouter: full softmax, stable top-8, renormalize, cast to bf16."""
import ml_dtypes
import numpy as np

TOP_K = 8
TIE_GAP = 2e-4


def bf16(x):
    return np.asarray(x, np.float64).astype(ml_dtypes.bfloat16).astype(np.float64)


def route(logits, normalize=True, descending=True):
    logits = np.asarray(logits, np.float64)
    p = np.exp(logits - logits.max(axis=-1, keepdims=True))
    p /= p.sum(axis=-1, keepdims=True)
    order = np.argsort(-p, axis=-1, kind="stable")
    ordered = np.take_along_axis(p, order, axis=-1)
    tied = np.any(ordered[:, :TOP_K] - ordered[:, 1:TOP_K + 1] < TIE_GAP, axis=-1)
    ids = order[:, :TOP_K]
    if not descending:
        ids = ids[:, ::-1]
    weights = np.take_along_axis(p, ids, axis=-1)
    if normalize:
        weights = weights / weights.sum(axis=-1, keepdims=True)
    return ids, weights, tied


def finish(ids, weights, tied):
    ids = np.asarray(ids, np.float64)
    weights = bf16(weights)
    ids[tied] = np.nan
    weights[tied] = np.nan
    return ids, weights


def run(logits):
    return finish(*route(logits))

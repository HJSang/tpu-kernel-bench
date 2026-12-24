"""Float64 oracle for the gpt-oss router: bf16 Linear, top-4, selected-logit softmax."""
import ml_dtypes
import numpy as np

TIE_STEPS = 2  # a gap under two bf16 steps of the logit is a tie: a valid solution may round a logit to a neighbour


def tie_gap(v):
    return TIE_STEPS * 2.0 ** (np.floor(np.log2(np.maximum(np.abs(v), 1e-30))) - 7)  # bf16 step at |v|


def bf16(x):
    return np.asarray(x, np.float64).astype(ml_dtypes.bfloat16).astype(np.float64)


def f64(x):
    return np.asarray(x, np.float64)


def softmax(x):
    exp = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return exp / np.sum(exp, axis=-1, keepdims=True)


def router_logits(x, w, b):
    return bf16(f64(x) @ f64(w) + f64(b))


def run(x, w, b, all_expert_softmax=False):
    logits = router_logits(x, w, b)
    order = np.argsort(-logits, axis=-1, kind="stable")
    sorted_logits = np.take_along_axis(logits, order, axis=-1)
    selected = order[:, :4]
    if all_expert_softmax:
        weights = np.take_along_axis(softmax(logits), selected, axis=-1)
    else:
        weights = softmax(sorted_logits[:, :4])
    weights = bf16(weights)
    ambiguous = np.any(sorted_logits[:, :4] - sorted_logits[:, 1:5] < tie_gap(sorted_logits[:, :4]), axis=-1)  # order and cut
    ids = selected.astype(np.float64)
    ids[ambiguous] = np.nan
    weights[ambiguous] = np.nan
    return ids, weights

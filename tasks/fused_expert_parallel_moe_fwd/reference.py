"""Independent float64 oracle for the complete routed MoE layer.

Only selected token/expert pairs are evaluated. Expert parallelism distributes
this arithmetic in the implementations; it does not change the global result.
"""
import numpy as np


def run(x, w1, w2, gating, *, topk=4, renormalize=True, **_):
    x = np.asarray(x, dtype=np.float64)
    w1 = np.asarray(w1, dtype=np.float64)
    w2 = np.asarray(w2, dtype=np.float64)
    logits = np.asarray(gating, dtype=np.float64)
    tokens, _ = x.shape
    experts = w1.shape[0]
    intermediate = w2.shape[1]
    if logits.shape != (tokens, experts):
        raise ValueError("gating must have shape [tokens, experts]")
    if not 0 < topk <= experts:
        raise ValueError("topk must select at least one and at most every expert")

    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    scores = np.exp(shifted)
    scores /= np.sum(scores, axis=-1, keepdims=True)
    # Sorting makes the oracle deterministic. The output is a weighted sum, so
    # selection order is not otherwise part of the contract.
    selected = np.argsort(-scores, axis=-1, kind="stable")[:, :topk]
    weights = np.take_along_axis(scores, selected, axis=-1)
    if renormalize:
        weights /= np.sum(weights, axis=-1, keepdims=True)

    out = np.zeros((tokens, w1.shape[1]), dtype=np.float64)
    for expert in range(experts):
        token_ids, slots = np.nonzero(selected == expert)
        if token_ids.size == 0:
            continue
        projected = x[token_ids] @ w1[expert]
        gate = projected[:, :intermediate]
        up = projected[:, intermediate:]
        activated = (gate / (1.0 + np.exp(-gate))) * up
        rows = activated @ w2[expert]
        # top-k contains no duplicate expert within a token, so token_ids are
        # unique for this expert and direct indexed accumulation is well defined.
        out[token_ids] += weights[token_ids, slots, None] * rows
    return out

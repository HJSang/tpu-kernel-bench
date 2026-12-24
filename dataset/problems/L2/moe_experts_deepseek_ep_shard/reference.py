"""Float64 DeepSeek-V3 EP-shard oracle; only selected experts are evaluated and one expert is converted at a time."""
import ml_dtypes
import numpy as np


def bf16(x):
    return np.asarray(x, np.float64).astype(ml_dtypes.bfloat16).astype(np.float64)


def f64(x):
    return np.asarray(x, np.float64)


def silu(x):
    return x / (1.0 + np.exp(-x))


def _mlp(x, w_gate, w_up, w_down):
    gate, up = bf16(x @ f64(w_gate)), bf16(x @ f64(w_up))
    hidden = bf16(bf16(silu(gate)) * up)
    return bf16(hidden @ f64(w_down))


def _run(x, local_ids, weights, w_gate, w_up, w_down, w_shared_gate, w_shared_up, w_shared_down,
         include_shared=True, invalid_as_expert=False, use_weights=True):
    x = f64(x)
    ids = np.asarray(local_ids)
    if invalid_as_expert:
        ids = np.where(ids < 0, w_gate.shape[0] - 1, ids)
    routed = np.zeros_like(x)
    for expert in range(w_gate.shape[0]):
        token, slot = np.nonzero(ids == expert)
        if token.size == 0:
            continue
        y = _mlp(x[token], w_gate[expert], w_up[expert], w_down[expert])
        if use_weights:
            y = bf16(y * f64(weights)[token, slot, None])
        # Valid expert ids are unique within a token, so these rows do not collide within this expert.
        routed[token] = bf16(routed[token] + y)
    if include_shared:
        shared = _mlp(x, w_shared_gate, w_shared_up, w_shared_down)
        routed = bf16(routed + shared)
    return routed


def run(x, local_ids, weights, w_gate, w_up, w_down, w_shared_gate, w_shared_up, w_shared_down):
    return _run(x, local_ids, weights, w_gate, w_up, w_down, w_shared_gate, w_shared_up, w_shared_down)

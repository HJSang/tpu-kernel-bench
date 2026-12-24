"""Float64, expert-looped oracle for the gpt-oss routed MoE block with HF bf16 roundings."""
import ml_dtypes
import numpy as np

ALPHA = 1.702
LIMIT = 7.0
TIE_STEPS = 2  # a gap under two bf16 steps of the logit is a tie: a valid solution may round a logit to a neighbour


def tie_gap(v):
    return TIE_STEPS * 2.0 ** (np.floor(np.log2(np.maximum(np.abs(v), 1e-30))) - 7)  # bf16 step at |v|


def bf16(x):
    return np.asarray(x, np.float64).astype(ml_dtypes.bfloat16).astype(np.float64)


def f64(x):
    return np.asarray(x, np.float64)


def linear(x, w, b):
    return bf16(f64(x) @ f64(w) + f64(b))


def softmax(x):
    exp = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return exp / np.sum(exp, axis=-1, keepdims=True)


def route(x, w, b, all_expert_softmax=False):
    logits = linear(x, w, b)
    order = np.argsort(-logits, axis=-1, kind="stable")
    sorted_logits = np.take_along_axis(logits, order, axis=-1)
    ids = order[:, :4]
    if all_expert_softmax:
        weights = np.take_along_axis(softmax(logits), ids, axis=-1)
    else:
        weights = softmax(sorted_logits[:, :4])
    ambiguous = sorted_logits[:, 3] - sorted_logits[:, 4] < tie_gap(sorted_logits[:, 3])
    return ids, bf16(weights), ambiguous


def activate(gate_up, layout="interleaved"):
    if layout == "interleaved":
        gate, up = gate_up[..., ::2], gate_up[..., 1::2]
    else:
        gate, up = np.split(gate_up, 2, axis=-1)
    gate = np.minimum(f64(gate), LIMIT)
    up = np.clip(f64(up), -LIMIT, LIMIT)
    sigmoid = bf16(1 / (1 + np.exp(-bf16(ALPHA * gate))))
    glu = bf16(gate * sigmoid)
    return bf16(bf16(up + 1) * glu)


def run(x, w_router, b_router, w_gate_up, b_gate_up, w_down, b_down,
        layout="interleaved", all_expert_softmax=False):
    ids, weights, ambiguous = route(x, w_router, b_router, all_expert_softmax)
    out = np.zeros_like(x, dtype=np.float64)
    for expert in range(w_gate_up.shape[0]):
        token, slot = np.where(ids == expert)
        if token.size == 0:
            continue
        gate_up = linear(x[token], w_gate_up[expert], b_gate_up[expert])
        gated = activate(gate_up, layout)
        expert_out = linear(gated, w_down[expert], b_down[expert])
        weighted = bf16(expert_out * weights[token, slot, None])
        for n, value in zip(token, weighted):
            out[n] = bf16(out[n] + value)
    out[ambiguous] = np.nan
    return out

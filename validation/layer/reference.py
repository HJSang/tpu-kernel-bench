"""Independent full-layer NumPy oracle with float64 accumulation and bfloat16 boundaries."""

import numpy as np

from dataset.problems.L2.qkv_proj_qknorm_rope.reference import run as project
from dataset.problems.L3.llama31_8b_layer_prefill.reference import mlp
from dataset.problems.L3.qwen3_4b_layer_decode import reference as qwen


def causal(q, k, v):
    n, heads, dim = q.shape
    group = heads // k.shape[1]
    attention = np.empty_like(q)
    for h in range(heads):
        kv = h // group
        for start in range(0, n, 256):
            end = min(start + 256, n)
            scores = qwen.bf16(q[start:end, h] @ k[:end, kv].T)
            scores = qwen.bf16(scores * dim ** -0.5)
            visible = np.arange(end)[None, :] <= np.arange(start, end)[:, None]
            scores = np.where(visible, scores, -np.inf)
            p = np.exp(scores - scores.max(axis=-1, keepdims=True))
            p = qwen.bf16(p / p.sum(axis=-1, keepdims=True))
            attention[start:end, h] = qwen.bf16(p @ v[:end, kv])
    return attention.reshape(n, -1)


def run(**data):
    if "k_cache" in data:
        return qwen.run(**data)
    a = qwen.rms_norm(data["x"], data["attn_norm"])
    q, k, v = project(a, data["wq"], data["wk"], data["wv"], data["q_norm"], data["k_norm"], data["seq_lens"])
    h = qwen.bf16(qwen.f64(data["x"]) + qwen.mm(causal(q, k, v), data["wo"]))
    f = qwen.rms_norm(h, data["ffn_norm"])
    hidden = qwen.bf16(h + mlp(f, data["w_gate"], data["w_up"], data["w_down"]))
    return hidden, k, v

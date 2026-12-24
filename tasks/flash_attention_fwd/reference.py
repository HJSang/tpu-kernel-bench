"""Causal scaled dot-product attention in float64 numpy. Independent of JAX and XLA on purpose."""
import numpy as np


def run(q, k, v, causal=True):
    q, k, v = (x.astype(np.float64) for x in (q, k, v))
    scale = q.shape[-1] ** -0.5
    future = np.triu(np.ones((q.shape[2], k.shape[2]), bool), 1)
    out = np.empty(q.shape, np.float64)
    for b in range(q.shape[0]):  # one (batch, head) at a time keeps the logits at seq x seq
        for h in range(q.shape[1]):
            logits = (q[b, h] @ k[b, h].T) * scale
            if causal:
                logits[future] = -np.inf
            p = np.exp(logits - logits.max(axis=-1, keepdims=True))
            out[b, h] = (p / p.sum(axis=-1, keepdims=True)) @ v[b, h]
    return out

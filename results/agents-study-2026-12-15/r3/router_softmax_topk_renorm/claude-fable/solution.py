"""Qwen3-MoE router: top-8 on the logits, then softmax over only the eight selected logits.

softmax is strictly monotonic, so the eight largest probabilities are the eight largest logits (same
order, same lowest-id-first tie rule), and renormalising the selected probabilities cancels the full
softmax denominator:  w_i = exp(l_i - l_top) / sum_j exp(l_j - l_top)  over the selected eight.
This drops the 128-wide max / exp / sum / divide passes of the baseline and keeps XLA's top_k.
"""
import jax
import jax.numpy as jnp

TOP_K = 8


def run(logits):
    vals, ids = jax.lax.top_k(logits, TOP_K)  # descending; equal values: lower expert id first
    w = jnp.exp(vals - vals[:, :1])  # vals[:, 0] is the row max: exponents <= 0, w[:, 0] == 1
    w = w / w.sum(axis=-1, keepdims=True)
    return ids.astype(jnp.int32), w.astype(jnp.bfloat16)

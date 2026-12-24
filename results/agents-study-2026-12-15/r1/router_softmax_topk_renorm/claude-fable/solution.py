"""Qwen3-MoE router: top-8 on the raw logits, then an 8-wide softmax.

softmax is strictly monotone per row, so the top-8 experts by probability are the top-8 by logit
(lax.top_k: lower expert id first on equal values), and the full-softmax denominator cancels in the
renormalisation: w_i = exp(l_i - l_top) / sum_j exp(l_j - l_top) over the eight selected logits.
This drops the three 128-wide passes (max, exp+sum, exp/div) the baseline runs before top_k.
"""
import jax
import jax.numpy as jnp

TOP_K = 8


def run(logits):
    vals, ids = jax.lax.top_k(logits, TOP_K)  # descending; equal values: lower expert id first
    e = jnp.exp(vals - vals[:, :1])  # top logit is column 0, so e <= 1 and e[:, 0] == 1
    weights = e / e.sum(axis=-1, keepdims=True)
    return ids.astype(jnp.int32), weights.astype(jnp.bfloat16)

"""Qwen3-MoE router: top-8 straight on the logits, then a softmax over only the 8 selected logits.

softmax is strictly monotonic per row, so the top-8 of the probabilities is the top-8 of the logits
(same order, same lower-id-first rule on exact ties). Renormalising the 8 selected probabilities
cancels the full partition function:  p_i / sum_top8(p) = exp(l_i - l_max) / sum_top8(exp(l_j - l_max)).
So the full [tokens, 128] softmax (max-reduce, exp, sum-reduce, divide) is never computed; the only
transcendental work is on [tokens, 8].
"""
import jax
import jax.numpy as jnp

TOP_K = 8


def run(logits):
    vals, ids = jax.lax.top_k(logits, TOP_K)  # descending; equal values: lower expert id first
    e = jnp.exp(vals - vals[:, :1])  # vals[:, 0] is the row max, so e[:, 0] == 1 and the sum is >= 1
    weights = e / e.sum(axis=-1, keepdims=True)
    return ids.astype(jnp.int32), weights.astype(jnp.bfloat16)

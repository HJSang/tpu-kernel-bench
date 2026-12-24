"""Gemma 3 scaled token embedding: bf16(embedding[ids] * 73.5).

Plain XLA, reduced to the two ops the math needs: one row gather and one bf16 multiply.
The baseline's `embedding[ids]` also emits a NumPy negative-index wrap (compare, add, select
on the ids) ahead of the gather; token ids are valid in-range ids by contract, so that step
is dropped and the gather reads the ids directly (the baseline's gather is likewise unclamped).
"""
import jax.numpy as jnp
from jax import lax

SCALE = 73.5


def run(embedding, ids):
    hidden = embedding.shape[1]
    dnums = lax.GatherDimensionNumbers(
        offset_dims=(1,), collapsed_slice_dims=(0,), start_index_map=(0,))
    rows = lax.gather(
        embedding, ids[:, None], dnums, slice_sizes=(1, hidden),
        mode=lax.GatherScatterMode.PROMISE_IN_BOUNDS)
    return rows * jnp.asarray(SCALE, dtype=jnp.bfloat16)

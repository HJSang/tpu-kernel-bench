"""Gemma 3 scaled token embedding: bf16(embedding[ids] * 73.5).

XLA gather + scale, as the baseline, minus the negative-index wrap-around
(lt/add/select on ids): token ids are in range by contract, so the gather
takes them directly with PROMISE_IN_BOUNDS.
"""
import jax.numpy as jnp
from jax import lax

SCALE = 73.5

_DNUMS = lax.GatherDimensionNumbers(
    offset_dims=(1,), collapsed_slice_dims=(0,), start_index_map=(0,))


def run(embedding, ids):
    rows = lax.gather(
        embedding, ids[:, None], _DNUMS, slice_sizes=(1, embedding.shape[1]),
        mode=lax.GatherScatterMode.PROMISE_IN_BOUNDS)
    return rows * jnp.asarray(SCALE, dtype=embedding.dtype)

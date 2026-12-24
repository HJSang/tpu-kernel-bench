"""Gemma 3 scaled token embedding: out = bf16(embedding[ids] * 73.5).

Plain XLA, like the baseline, minus the signed-index wrap that NumPy-style indexing adds in front of the
gather (compare / add / select over ids). Token ids are valid and in range by contract, so the gather
reads them directly; XLA's gather clamps, so nothing can read out of bounds.
"""
import jax.numpy as jnp
from jax import lax

SCALE = 73.5  # sqrt(5376) after HF rounds its scale buffer to bf16

_DNUMS = lax.GatherDimensionNumbers(offset_dims=(1,), collapsed_slice_dims=(0,), start_index_map=(0,))


def run(embedding, ids):
    tokens = ids.shape[0]
    hidden = embedding.shape[1]
    rows = lax.gather(
        embedding,
        lax.reshape(ids, (tokens, 1)),
        _DNUMS,
        slice_sizes=(1, hidden),
        mode=lax.GatherScatterMode.PROMISE_IN_BOUNDS,
    )
    return rows * jnp.asarray(SCALE, dtype=embedding.dtype)

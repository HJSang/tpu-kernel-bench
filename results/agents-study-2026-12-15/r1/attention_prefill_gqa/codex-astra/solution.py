"""Causal GQA in row blocks, with one pair of batched GEMMs per block."""

import jax
import jax.numpy as jnp
from jax import lax


def _bmm(lhs, rhs, *, transpose_rhs=False):
    rhs_axis = 2 if transpose_rhs else 1
    return lax.dot_general(
        lhs, rhs, (((2,), (rhs_axis,)), ((0,), (0,))),
        preferred_element_type=jnp.float32,
    )


def _attention(q, k, v, blocks):
    batch, tokens, heads, width = q.shape
    kv_heads = k.shape[2]
    groups = heads // kv_heads
    streams = batch * kv_heads

    # Each row block includes all query heads sharing a KV head. This keeps
    # the GEMMs tall even as we cut off most of the upper triangle.
    rows = tokens // blocks

    # [block, batch * kv_head, group * row, channel]
    queries = q.reshape(batch, blocks, rows, heads, width)
    queries = queries.transpose(1, 0, 3, 2, 4).reshape(
        blocks, streams, groups * rows, width
    )
    keys = k.swapaxes(1, 2).reshape(streams, tokens, width)
    values = v.swapaxes(1, 2).reshape(streams, tokens, width)

    parts = []
    for i in range(blocks):
        start = i * rows
        stop = start + rows
        scores = _bmm(queries[i], keys[:, :stop], transpose_rhs=True)
        scores = scores.astype(jnp.bfloat16) * (width ** -0.5)

        # Restore the head axis for the mask. Each row sees all its valid
        # keys at once, so we round probabilities only after normalization.
        scores = scores.reshape(batch * heads, rows, stop)
        allowed = jnp.arange(start, stop)[:, None] >= jnp.arange(stop)[None, :]
        scores = jnp.where(allowed, scores, jnp.finfo(jnp.bfloat16).min)
        weights = jax.nn.softmax(scores.astype(jnp.float32), axis=-1)
        weights = weights.astype(jnp.bfloat16).reshape(streams, groups * rows, stop)
        out = _bmm(weights, values[:, :stop])
        parts.append(out.astype(q.dtype).reshape(batch, heads, rows, width))

    return jnp.stack(parts, axis=1).transpose(0, 1, 3, 2, 4).reshape(q.shape)


def run(q, k, v):
    tokens = q.shape[1]
    groups = q.shape[2] // k.shape[2]
    # Keep at least 2048 query rows per GEMM and align key prefixes to 256.
    for blocks in (8, 4, 2):
        if tokens % (256 * blocks) == 0 and groups * (tokens // blocks) >= 2048:
            return _attention(q, k, v, blocks)
    return _attention(q, k, v, 1)

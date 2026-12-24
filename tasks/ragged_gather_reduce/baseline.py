"""Materialized plain-JAX/XLA MoE combine with FP32 accumulation."""

import jax.numpy as jnp


def run(x, indices, topk_weights, valid_rows_mask):
    gathered = x[indices].astype(jnp.float32)
    weighted = gathered * topk_weights.astype(jnp.float32)[..., None]
    weighted = jnp.where(valid_rows_mask[..., None], weighted, 0.0)
    return jnp.sum(weighted, axis=1, dtype=jnp.float32).astype(x.dtype)

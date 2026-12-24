"""Grouped matmul in plain JAX, with float32 products and accumulation."""
import jax.numpy as jnp


def run(lhs, rhs, group_sizes):
    group_ends = jnp.cumsum(group_sizes)
    rows = jnp.arange(lhs.shape[0], dtype=jnp.int32)
    group_ids = jnp.searchsorted(group_ends, rows, side="right")
    row_rhs = rhs[group_ids]
    return jnp.einsum(
        "mk,mkn->mn", lhs, row_rhs, preferred_element_type=jnp.float32
    )

"""Grouped matrix multiplication with large K/N tiles on TPU."""
import jax
import jax.numpy as jnp
from jax.experimental.pallas.ops.tpu.megablox import ops


def run(lhs, rhs, group_sizes):
    k = lhs.shape[1]
    n = rhs.shape[2]
    return ops.gmm(
        lhs,
        rhs,
        group_sizes,
        preferred_element_type=jnp.float32,
        tiling=(128, k, n),
        transpose_rhs=False,
        interpret=jax.default_backend() != "tpu",
    )

"""Grouped matmul with shape-specialized MegaBlocks tiling."""
import jax
import jax.numpy as jnp
from jax.experimental.pallas.ops.tpu.megablox import ops


def run(lhs, rhs, group_sizes):
    m, k = lhs.shape
    n = rhs.shape[2]
    # The timed shapes have ample K/N tiles for a single-step accumulation.
    # Keep the conservative upstream tiling for the small irregular cases.
    if m >= 1024:
        tiling = (128, k, n)
    else:
        tiling = (128, 128, 128)
    return ops.gmm(
        lhs,
        rhs,
        group_sizes,
        jnp.float32,
        tiling,
        None,
        None,
        transpose_rhs=False,
        interpret=jax.default_backend() != "tpu",
    )

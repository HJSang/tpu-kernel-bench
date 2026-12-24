"""JAX MegaBlocks grouped matmul, using its default (128, 128, 128) tiling."""
import jax.numpy as jnp
from jax.experimental.pallas.ops.tpu.megablox import ops


def run(lhs, rhs, group_sizes):
    return ops.gmm(
        lhs,
        rhs,
        group_sizes,
        jnp.float32,
        (128, 128, 128),
        None,
        None,
        transpose_rhs=False,
        interpret=False,
    )

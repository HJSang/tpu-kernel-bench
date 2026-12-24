"""Grouped matmul using larger Pallas tiles for a single TPU v7x core."""
import jax
import jax.numpy as jnp
from jax.experimental.pallas.ops.tpu.megablox import ops


def run(lhs, rhs, group_sizes):
    # All scored shapes have k and n divisible by 256.  Larger K/N tiles
    # reduce sequential Pallas program instances fourfold without increasing
    # padded work at group boundaries.  The M tile stays at 128 because these
    # nonuniform groups make larger M tiles compute many unnecessary rows.
    # The upstream implementation also handles partial K/N tiles and shared
    # M tiles (including empty groups), which the small shapes exercise.
    return ops.gmm(
        lhs,
        rhs,
        group_sizes,
        jnp.float32,
        (128, 256, 256),
        None,
        None,
        transpose_rhs=False,
        interpret=jax.default_backend() != "tpu",
    )

"""Grouped BF16 matmul with resident activations and streamed expert weights."""

import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _kernel(sizes, x, weights, out, cursor):
    g = pl.program_id(0)
    m, n = out.shape

    @pl.when(g == 0)
    def init():
        cursor[0] = jnp.int32(0)

    start = cursor[0]
    size = sizes[g]
    end = start + size
    cursor[0] = end

    # Start at a BF16 vector tile boundary. Count only the 128-row
    # products needed to cover [start, end), even for very large groups.
    first = start >> 4
    count = jnp.where(size == 0, 0, (end - first * 16 + 127) >> 7)

    def multiply(i, _):
        # Slide the last window back if it would read beyond x.
        base = jnp.minimum(first + i * 8, (m - 128) // 16) * 16
        rows = pl.ds(base, 128)
        product = lax.dot_general(
            x[rows, :], weights[...],
            dimension_numbers=(((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        # Groups run in order. Preserve the finished prefix. All rows past
        # this group's end will be overwritten by their actual owners.
        row = lax.broadcasted_iota(jnp.int32, (128, n), 0)
        out[rows, :] = lax.select(row >= start - base, product, out[rows, :])

    lax.fori_loop(0, count, multiply, None)


def run(lhs, rhs, group_sizes):
    m, k = lhs.shape
    groups, _, n = rhs.shape
    # Zero pad partial MXU tiles outside the kernel.
    if k % 128:
        lhs = jnp.pad(lhs, ((0, 0), (0, -k % 128)))
    if k % 128 or n % 128:
        rhs = jnp.pad(rhs, ((0, 0), (0, -k % 128), (0, -n % 128)))
    _, k_pad, n_pad = rhs.shape

    # Constant maps keep x and out in VMEM across the sequential grid.
    # Only the RHS index changes, so Pallas can prefetch the next expert.
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1,
        grid=(groups,),
        in_specs=[
            pl.BlockSpec((m, k_pad), lambda g, sizes: (0, 0)),
            pl.BlockSpec((None, k_pad, n_pad), lambda g, sizes: (g, 0, 0)),
        ],
        out_specs=pl.BlockSpec((m, n_pad), lambda g, sizes: (0, 0)),
        scratch_shapes=[pltpu.SMEM((1,), jnp.int32)],
    )
    options = {}
    if jax.default_backend() != "tpu":
        options["interpret"] = pltpu.InterpretParams()
    result = pl.pallas_call(
        _kernel,
        out_shape=jax.ShapeDtypeStruct((m, n_pad), jnp.float32),
        grid_spec=grid_spec,
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",)),
        **options,
    )(group_sizes, lhs, rhs)
    return result[:, :n]

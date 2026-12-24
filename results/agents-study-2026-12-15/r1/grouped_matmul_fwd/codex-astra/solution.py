"""Grouped BF16 matmul with a resident left matrix and streaming expert weights."""

import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _group_kernel(sizes, lhs, weights, out, offset):
    group = pl.program_id(0)
    m, n = out.shape

    @pl.when(group == 0)
    def init():
        offset[0] = jnp.int32(0)

    start = offset[0]
    size = sizes[group]
    end = start + size
    offset[0] = end

    # Only round the group start back to a BF16 vector boundary. Consecutive
    # 128-row dots can then cover it with at most 15 leading rows of overlap.
    first = lax.div(start, 16)
    count = jnp.where(size == 0, 0, pl.cdiv(end - first * 16, 128))

    @pl.loop(0, count)
    def compute(i):
        # Slide the final window back if it would read beyond the matrix.
        base = 16 * jnp.minimum(first + i * 8, (m - 128) // 16)
        rows = pl.ds(base, 128)
        tile = jnp.dot(lhs[rows, :], weights[...], preferred_element_type=jnp.float32)
        # Groups run in order. Protect completed rows, allowing later groups
        # to overwrite speculative results past the end of this group.
        row = lax.broadcasted_iota(jnp.int32, (128, n), 0)
        pltpu.store(out.at[rows, :], tile, mask=row >= start - base)


def run(lhs, rhs, group_sizes):
    m, k = lhs.shape
    groups, _, n = rhs.shape
    pad_k = -k % 128
    pad_n = -n % 128
    if pad_k or pad_n:
        lhs = jnp.pad(lhs, ((0, 0), (0, pad_k)))
        rhs = jnp.pad(rhs, ((0, 0), (0, pad_k), (0, pad_n)))
    k_block, n_block = rhs.shape[1:]

    # The input and output row blocks stay in VMEM across the entire grid.
    # Only the weight block changes, so each expert is fetched just once.
    result = pl.pallas_call(
        _group_kernel,
        out_shape=jax.ShapeDtypeStruct((m, n_block), jnp.float32),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(groups,),
            in_specs=[
                pl.BlockSpec((m, k_block), lambda g, sizes: (0, 0)),
                pl.BlockSpec((None, k_block, n_block), lambda g, sizes: (g, 0, 0)),
            ],
            out_specs=pl.BlockSpec((m, n_block), lambda g, sizes: (0, 0)),
            scratch_shapes=[pltpu.SMEM((1,), jnp.int32)],
        ),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",)),
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else False,
    )(group_sizes, lhs, rhs)
    return result[:, :n]

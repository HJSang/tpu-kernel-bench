"""Grouped BF16 matmul with a resident left matrix and streaming weights."""

import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _group_kernel(sizes, x, weights, out, offset):
    group = pl.program_id(1)
    m = x.shape[0]
    rows = min(m, 256, out.shape[1])

    # Groups run in order within a column panel. Keep the prefix sum in SMEM.
    @pl.when(group == 0)
    def reset():
        offset[0] = jnp.int32(0)

    start = offset[0]
    size = sizes[group]
    end = start + size
    offset[0] = end

    # Start at the preceding BF16 vector tile. A long group can require
    # several consecutive row blocks, all using the same resident weights.
    first = start >> 4
    count = (end - first * 16 + rows - 1) >> (rows.bit_length() - 1)
    count = jnp.where(size == 0, 0, count)

    def multiply(i, _):
        # Shift the final window back if necessary to keep all loads in bounds.
        tile = jnp.minimum(first + i * (rows // 16), (m - rows) // 16)
        base = tile * 16
        window = pl.ds(base, rows)
        result = jnp.dot(
            x[window, :], weights[...], preferred_element_type=jnp.float32
        )

        # Only the prefix is final. Later groups overwrite any excess rows
        # before this output panel leaves VMEM.
        row = lax.broadcasted_iota(jnp.int32, result.shape, 0)
        pltpu.store(out.at[window, :], result, mask=row >= start - base)

    lax.fori_loop(0, count, multiply, None)


def run(lhs, rhs, group_sizes):
    m, k = lhs.shape
    groups, _, n = rhs.shape
    # Pad irregular K and N explicitly. The benchmark's timed shapes need
    # neither padding nor a final slice.
    pad_k = -k % 128
    panel = min(512, pl.cdiv(n, 128) * 128)
    pad_n = -n % panel
    if pad_k:
        lhs = jnp.pad(lhs, ((0, 0), (0, pad_k)))
    if pad_n or pad_k:
        rhs = jnp.pad(rhs, ((0, 0), (0, pad_k), (0, pad_n)))

    grid = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1,
        grid=((n + pad_n) // panel, groups),
        in_specs=[
            pl.BlockSpec(lhs.shape, lambda p, g, sizes: (0, 0)),
            pl.BlockSpec(
                (None, k + pad_k, panel), lambda p, g, sizes: (g, 0, p)
            ),
        ],
        out_specs=pl.BlockSpec((m, panel), lambda p, g, sizes: (0, p)),
        scratch_shapes=[pltpu.SMEM((1,), jnp.int32)],
    )
    compute = pl.pallas_call(
        _group_kernel,
        out_shape=jax.ShapeDtypeStruct((m, n + pad_n), jnp.float32),
        grid_spec=grid,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "arbitrary")
        ),
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else False,
    )
    out = compute(group_sizes, lhs, rhs)
    return out[:, :n] if pad_n else out

"""Grouped matmul (MegaBlocks-style forward) as one Pallas TPU kernel.

Work list: one grid step per (group, m-tile) intersection, in row order, so every group's rhs
([k, n], whole) is DMA'd once and every lhs m-tile once.  The output block stays resident in VMEM
while consecutive steps visit the same m tile; each step writes its own rows (row >= group start,
later groups overwrite the rows past the group's end).  Full k and n per step (no reduction axis).
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _kernel(gid_ref, mtile_ref, gstart_ref, total_ref, lhs_ref, rhs_ref, out_ref, *, tm):
    t = pl.program_id(0)

    @pl.when(t < total_ref[0])
    def _():
        g = gid_ref[t]
        tile_start = mtile_ref[t] * tm
        start = gstart_ref[g]
        dot = jnp.dot(lhs_ref[...], rhs_ref[0], preferred_element_type=jnp.float32)

        @pl.when(start <= tile_start)
        def _():
            out_ref[...] = dot

        @pl.when(start > tile_start)
        def _():
            rows = tile_start + jax.lax.broadcasted_iota(jnp.int32, (tm, 1), 0)
            out_ref[...] = jnp.where(rows >= start, dot, out_ref[...])


def _metadata(group_sizes, m, tm, num_tiles):
    gs = group_sizes.astype(jnp.int32)
    ends = jnp.cumsum(gs)
    starts = ends - gs
    first = starts // tm
    last = (ends - 1) // tm
    count = jnp.where(gs > 0, last - first + 1, 0)
    cum = jnp.cumsum(count)
    total = cum[-1]
    t = jnp.minimum(jnp.arange(num_tiles, dtype=jnp.int32), total - 1)
    gid = jnp.sum((cum[None, :] <= t[:, None]).astype(jnp.int32), axis=1)
    gid = jnp.minimum(gid, gs.shape[0] - 1)
    mtile = first[gid] + t - (cum[gid] - count[gid])
    mtile = jnp.clip(mtile, 0, m // tm - 1)
    return gid, mtile, starts, total.reshape(1)


def run(lhs, rhs, group_sizes):
    m, k = lhs.shape
    num_groups, _, n = rhs.shape
    tm = 256 if m % 256 == 0 else 128
    num_tiles = m // tm + num_groups - 1
    gid, mtile, starts, total = _metadata(group_sizes, m, tm, num_tiles)

    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()

    return pl.pallas_call(
        functools.partial(_kernel, tm=tm),
        out_shape=jax.ShapeDtypeStruct((m, n), jnp.float32),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=4,
            grid=(num_tiles,),
            in_specs=[
                pl.BlockSpec((tm, k), lambda t, gid, mt, gs, tot: (mt[t], 0)),
                pl.BlockSpec((1, k, n), lambda t, gid, mt, gs, tot: (gid[t], 0, 0)),
            ],
            out_specs=pl.BlockSpec((tm, n), lambda t, gid, mt, gs, tot: (mt[t], 0)),
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=48 * 1024 * 1024,
        ),
        cost_estimate=pl.CostEstimate(
            flops=2 * m * k * n,
            transcendentals=0,
            bytes_accessed=m * k * 2 + num_groups * k * n * 2 + m * n * 4,
        ),
        **kwargs,
    )(gid, mtile, starts, total, lhs, rhs)

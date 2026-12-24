"""Grouped matmul (MegaBlocks-style forward) as one Pallas TPU kernel with large tiles.

Each grid step handles one (group, m-tile) visit with the full k and n extent in a single block:
out_tile[rows of group] = lhs_tile @ rhs[group]. Visits are ordered by m tile, so the output
block stays resident in VMEM while consecutive groups fill disjoint rows of it; rhs[group] is
only re-fetched when the group changes.
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _kernel(gid_ref, tid_ref, off_ref, nact_ref, lhs_ref, rhs_ref, out_ref, *, tm):
    i = pl.program_id(0)

    @pl.when(i < nact_ref[0])
    def _():
        g = gid_ref[i]
        t = tid_ref[i]
        start = off_ref[g]
        end = off_ref[g + 1]
        acc = jnp.dot(lhs_ref[...], rhs_ref[0], preferred_element_type=jnp.float32)
        rows = t * tm + jax.lax.broadcasted_iota(jnp.int32, (tm, 1), 0)
        mask = (rows >= start) & (rows < end)
        out_ref[...] = jnp.where(mask, acc, out_ref[...])


def run(lhs, rhs, group_sizes):
    m, k = lhs.shape
    num_groups, _, n = rhs.shape
    if m % 256 == 0 and m >= 1024:
        tm = 256
    elif m % 128 == 0:
        tm = 128
    else:
        tm = m
    tiles_m = m // tm
    num_steps = tiles_m + num_groups - 1

    gs = group_sizes.astype(jnp.int32)
    ends = jnp.cumsum(gs)
    offsets = jnp.concatenate([jnp.zeros((1,), jnp.int32), ends]).astype(jnp.int32)
    starts = offsets[:-1]
    first_tile = starts // tm
    last_tile = (ends + tm - 1) // tm
    tiles_per_group = jnp.where(gs > 0, last_tile - first_tile, 0).astype(jnp.int32)
    nact = jnp.sum(tiles_per_group).astype(jnp.int32)
    visit_start = jnp.cumsum(tiles_per_group) - tiles_per_group

    steps = jnp.arange(num_steps, dtype=jnp.int32)
    # group for each step: number of groups whose visits end at or before this step
    visit_end = visit_start + tiles_per_group
    gid = jnp.sum(visit_end[None, :] <= steps[:, None], axis=1).astype(jnp.int32)
    gid = jnp.minimum(gid, num_groups - 1)
    # padded steps: repeat the last real visit (same blocks, no compute)
    last_step = jnp.maximum(nact - 1, 0)
    gid_last = jnp.sum(visit_end <= last_step).astype(jnp.int32)
    gid_last = jnp.minimum(gid_last, num_groups - 1)
    active = steps < nact
    gid = jnp.where(active, gid, gid_last)
    eff_step = jnp.where(active, steps, last_step)
    tid = first_tile[gid] + (eff_step - visit_start[gid])
    tid = jnp.clip(tid, 0, tiles_m - 1).astype(jnp.int32)
    nact_arr = nact.reshape((1,))

    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()

    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=4,
        grid=(num_steps,),
        in_specs=[
            pl.BlockSpec((tm, k), lambda i, g, t, o, na: (t[i], 0)),
            pl.BlockSpec((1, k, n), lambda i, g, t, o, na: (g[i], 0, 0)),
        ],
        out_specs=pl.BlockSpec((tm, n), lambda i, g, t, o, na: (t[i], 0)),
    )
    return pl.pallas_call(
        functools.partial(_kernel, tm=tm),
        grid_spec=grid_spec,
        out_shape=jax.ShapeDtypeStruct((m, n), jnp.float32),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=48 * 1024 * 1024,
        ),
        **kwargs,
    )(gid, tid, offsets, nact_arr, lhs, rhs)

"""Grouped matmul forward for TPU v7x: one Pallas grid step per (m-tile, group) intersection.

The upstream MegaBlocks kernel walks a (n-tiles, m-tile visits, k-tiles) grid of 128^3 matmuls, so its
time is per-step pipeline overhead plus a long chain of small XLA metadata ops. Here every grid step
multiplies a whole [128, k] lhs tile by the whole [k, n] rhs of one group, so there are only
m/128 + num_groups - 1 steps, and the metadata is a few fused compare-and-sum ops.
"""
import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_TM = 128  # m tile: the same rows-per-visit as the upstream kernel, so no more MXU work than it does


def _xla_fallback(lhs, rhs, group_sizes):
    """Plain JAX path for shapes the kernel does not take (k or n not a multiple of 128)."""
    group_ends = jnp.cumsum(group_sizes)
    rows = jnp.arange(lhs.shape[0], dtype=jnp.int32)
    group_ids = jnp.searchsorted(group_ends, rows, side="right")
    return jnp.einsum("mk,mkn->mn", lhs, rhs[group_ids], preferred_element_type=jnp.float32)


def _segments(group_sizes, m, tm):
    """Cut [0, m) at every m-tile start and every group start; each piece is one grid step.

    Returns one int32 vector [bounds (steps + 1) | group id (steps) | m-tile id (steps)]. Step i owns
    rows bounds[i]:bounds[i + 1], all inside one tile and one group. Pieces can be empty (a group
    start on a tile start, an empty group); those steps do nothing and reuse a neighbour's blocks.
    """
    num_groups = group_sizes.shape[0]
    tiles_m = m // tm
    ends = jnp.cumsum(group_sizes.astype(jnp.int32))  # [G], ends[-1] == m
    tile_starts = jnp.arange(tiles_m, dtype=jnp.int32) * tm
    if num_groups > 1:
        offs = ends[:-1]  # starts of groups 1..G-1, sorted
        # Stable merge of the two sorted lists by rank (tile starts first on ties), without a sort.
        rank_tile = jnp.arange(tiles_m, dtype=jnp.int32) + jnp.sum(
            (offs[None, :] < tile_starts[:, None]).astype(jnp.int32), axis=1)
        rank_off = jnp.arange(num_groups - 1, dtype=jnp.int32) + jnp.sum(
            (tile_starts[None, :] <= offs[:, None]).astype(jnp.int32), axis=1)
        elems = jnp.concatenate([tile_starts, offs])
        ranks = jnp.concatenate([rank_tile, rank_off])
        steps = tiles_m + num_groups - 1
        slot = jnp.arange(steps, dtype=jnp.int32)
        starts = jnp.sum(jnp.where(ranks[None, :] == slot[:, None], elems[None, :], 0), axis=1)
    else:
        starts = tile_starts
    starts = starts.astype(jnp.int32)
    row = jnp.minimum(starts, m - 1)  # a piece starting at m is empty; park it on the last row
    group_ids = jnp.sum((ends[None, :] <= row[:, None]).astype(jnp.int32), axis=1)
    group_ids = jnp.minimum(group_ids, num_groups - 1).astype(jnp.int32)
    tile_ids = lax.shift_right_logical(row, jnp.int32(tm.bit_length() - 1))  # row // tm, tm a power of two
    bounds = jnp.concatenate([starts, jnp.full((1,), m, jnp.int32)])
    return jnp.concatenate([bounds, group_ids, tile_ids])


def _gmm_kernel(meta_ref, lhs_ref, rhs_ref, out_ref, *, steps, tm):
    i = pl.program_id(0)
    start = meta_ref[i]
    end = meta_ref[i + 1]

    @pl.when(end > start)
    def _compute():
        row0 = meta_ref[2 * steps + 1 + i] * tm
        acc = lax.dot_general(
            lhs_ref[...],
            rhs_ref[...],
            dimension_numbers=(((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        rows = lax.broadcasted_iota(jnp.int32, acc.shape, 0) + row0
        mask = jnp.logical_and(rows >= start, rows < end)
        # The out tile stays in VMEM while consecutive steps (groups sharing the tile) visit it.
        out_ref[...] = lax.select(mask, acc, out_ref[...])


def run(lhs, rhs, group_sizes):
    m, k = lhs.shape
    num_groups, _, n = rhs.shape
    tm = _TM
    if m % tm or k % 128 or n % 128 or num_groups < 1:
        return _xla_fallback(lhs, rhs, group_sizes)

    steps = m // tm + num_groups - 1
    meta = _segments(group_sizes, m, tm)

    def lhs_index(i, meta_ref):
        return meta_ref[2 * steps + 1 + i], 0

    def rhs_index(i, meta_ref):
        return meta_ref[steps + 1 + i], 0, 0

    def out_index(i, meta_ref):
        return meta_ref[2 * steps + 1 + i], 0

    interpret = False if jax.default_backend() == "tpu" else pltpu.InterpretParams()
    call = pl.pallas_call(
        functools.partial(_gmm_kernel, steps=steps, tm=tm),
        out_shape=jax.ShapeDtypeStruct((m, n), jnp.float32),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(steps,),
            in_specs=[
                pl.BlockSpec((tm, k), lhs_index),
                pl.BlockSpec((None, k, n), rhs_index),
            ],
            out_specs=pl.BlockSpec((tm, n), out_index),
        ),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",)),
        interpret=interpret,
    )
    return call(meta, lhs, rhs)

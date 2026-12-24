"""Grouped matmul (MegaBlocks forward) for TPU v7x: one full-(k, n) MXU matmul per (m-tile, group) visit.

The row axis is cut at every m-tile start and every group start. Each resulting segment lies in one
tile and one group, so a grid step ("visit") loads that tile of lhs and that group's whole rhs matrix,
does one bf16 x bf16 -> f32 matmul over the full k and n extents, and stores only the segment's rows.
Compared with the (128, 128, 128) tiling this takes (k/128)*(n/128) times fewer grid steps, needs no
accumulator read-modify-write across k tiles, and reads each rhs matrix from HBM exactly once.
"""
import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_TM = 128  # rows per m tile; every workload's m is a multiple of 128


def _visit_metadata(group_sizes, m, tm):
    """Per visit: m tile, group, and the [lo, hi) rows of the tile it owns. A few tiny fused XLA ops."""
    num_groups = group_sizes.shape[0]
    tiles = m // tm
    sizes = group_sizes.astype(jnp.int32)
    tile_starts = jnp.arange(tiles, dtype=jnp.int32) * tm
    if num_groups > 1:
        idx = jnp.arange(num_groups - 1, dtype=jnp.int32)
        upto = jnp.arange(num_groups, dtype=jnp.int32)[None, :] <= idx[:, None]
        # ends[j] = start of group j + 1 (a cumulative sum written as one masked reduction).
        ends = jnp.sum(jnp.where(upto, sizes[None, :], 0), axis=1, dtype=jnp.int32)
        points = jnp.concatenate([tile_starts, ends])
    else:
        ends = None
        points = tile_starts
    visits = points.shape[0]  # tiles + num_groups - 1
    # Sort the cut points without a sort op: the v-th smallest is the least point with > v points <= it.
    count_le = jnp.sum(points[None, :] <= points[:, None], axis=1, dtype=jnp.int32)
    want = jnp.arange(1, visits + 1, dtype=jnp.int32)
    p = jnp.min(jnp.where(count_le[None, :] >= want[:, None], points[None, :], m), axis=1)
    p_next = jnp.concatenate([p[1:], jnp.full((1,), m, jnp.int32)])
    tile_ids = jnp.minimum(p // tm, tiles - 1)
    if ends is None:
        group_ids = jnp.zeros((visits,), jnp.int32)
    else:
        # The group that owns row p: the number of groups that end at or before it (skips empty groups).
        group_ids = jnp.sum(ends[None, :] <= p[:, None], axis=1, dtype=jnp.int32)
    lo = p - tile_ids * tm
    hi = p_next - tile_ids * tm
    return tile_ids, group_ids, lo, hi


def run(lhs, rhs, group_sizes):
    m, k = lhs.shape
    num_groups, _, n = rhs.shape
    tm = _TM
    # The kernel only ever sees MXU-aligned k and n: pad irregular ones with zeros (no timed workload).
    kp = -(-k // 128) * 128
    np_ = -(-n // 128) * 128
    if kp != k:
        lhs = jnp.pad(lhs, ((0, 0), (0, kp - k)))
    if kp != k or np_ != n:
        rhs = jnp.pad(rhs, ((0, 0), (0, kp - k), (0, np_ - n)))

    tile_ids, group_ids, lo, hi = _visit_metadata(group_sizes, m, tm)
    visits = tile_ids.shape[0]

    def kernel(tile_ref, group_ref, lo_ref, hi_ref, lhs_ref, rhs_ref, out_ref):
        del tile_ref, group_ref
        v = pl.program_id(0)
        row_lo = lo_ref[v]
        row_hi = hi_ref[v]

        @pl.when(row_hi > row_lo)
        def _compute():
            acc = lax.dot_general(
                lhs_ref[...],
                rhs_ref[...],
                dimension_numbers=(((1,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
            rows = lax.broadcasted_iota(jnp.int32, (tm, np_), 0)
            mask = jnp.logical_and(rows >= row_lo, rows < row_hi)
            # Visits to one m tile are consecutive, so the output block stays in VMEM between them.
            out_ref[...] = lax.select(mask, acc, out_ref[...])

    def lhs_index(v, tile_ref, group_ref, lo_ref, hi_ref):
        del group_ref, lo_ref, hi_ref
        return tile_ref[v], 0

    def rhs_index(v, tile_ref, group_ref, lo_ref, hi_ref):
        del tile_ref, lo_ref, hi_ref
        return group_ref[v], 0, 0

    def out_index(v, tile_ref, group_ref, lo_ref, hi_ref):
        del group_ref, lo_ref, hi_ref
        return tile_ref[v], 0

    on_tpu = jax.default_backend() == "tpu"
    out = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((m, np_), jnp.float32),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=4,
            in_specs=[
                pl.BlockSpec((tm, kp), lhs_index),
                pl.BlockSpec((None, kp, np_), rhs_index),
            ],
            out_specs=pl.BlockSpec((tm, np_), out_index),
            grid=(visits,),
        ),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",)),
        cost_estimate=pl.CostEstimate(
            flops=2 * m * kp * np_,
            bytes_accessed=2 * m * kp + 2 * num_groups * kp * np_ + 4 * m * np_,
            transcendentals=0,
        ),
        **({} if on_tpu else {"interpret": pltpu.InterpretParams()}),
    )(tile_ids, group_ids, lo, hi, lhs, rhs)
    if np_ != n:
        out = out[:, :n]
    return out

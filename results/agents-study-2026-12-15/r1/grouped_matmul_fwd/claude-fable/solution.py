"""Grouped matmul (MegaBlocks forward) for TPU v7x: one grid step per group.

The whole lhs and the whole output stay in VMEM for the entire call (constant
block index, so each is moved exactly once); the grid walks the groups and only
rhs[g] (k x n) is fetched per step, prefetched while the previous group runs.
Inside a step, every 128-row lhs tile that intersects the group's row range is
multiplied by the full rhs[g] in one MXU matmul (bf16 operands, f32
accumulation) and stored under a row mask. Group offsets are derived in the
kernel from the scalar-prefetched group_sizes, so there is no XLA-side
metadata program at all.
"""
import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_TM = 128  # lhs rows per MXU matmul
_LANE = 128


def _round_up(x, to):
    return (x + to - 1) // to * to


def _kernel(sizes_ref, lhs_ref, rhs_ref, out_ref, *, num_groups, m_tiles, tm, n):
    g = pl.program_id(0)

    # Row range [start, end) owned by this group.
    start = jnp.int32(0)
    for j in range(num_groups - 1):
        start = start + jnp.where(j < g, sizes_ref[j], 0)
    end = start + sizes_ref[g]
    nonempty = end > start

    for t in range(m_tiles):
        lo = t * tm
        hi = lo + tm
        touches = jnp.logical_and(
            nonempty, jnp.logical_and(start < hi, end > lo)
        )

        @pl.when(touches)
        def _tile(lo=lo, hi=hi):
            acc = lax.dot_general(
                lhs_ref[lo:hi, :],
                rhs_ref[...],
                dimension_numbers=(((1,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
            rows = lax.broadcasted_iota(jnp.int32, (tm, n), 0) + lo
            mask = jnp.logical_and(rows >= start, rows < end)
            out_ref[lo:hi, :] = lax.select(mask, acc, out_ref[lo:hi, :])


def run(lhs, rhs, group_sizes):
    m, k = lhs.shape
    num_groups, _, n = rhs.shape
    group_sizes = group_sizes.astype(jnp.int32)

    # Keep every kernel shape on (8, 128) tiles; only irregular shapes pay for this.
    mp, kp, np_ = _round_up(m, _TM), _round_up(k, _LANE), _round_up(n, _LANE)
    if (mp, kp) != (m, k):
        lhs = jnp.pad(lhs, ((0, mp - m), (0, kp - k)))
    if (kp, np_) != (k, n):
        rhs = jnp.pad(rhs, ((0, 0), (0, kp - k), (0, np_ - n)))

    kernel = functools.partial(
        _kernel, num_groups=num_groups, m_tiles=mp // _TM, tm=_TM, n=np_
    )
    on_tpu = jax.default_backend() == "tpu"
    out = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((mp, np_), jnp.float32),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(num_groups,),
            in_specs=[
                pl.BlockSpec((mp, kp), lambda g, sizes: (0, 0)),
                pl.BlockSpec((None, kp, np_), lambda g, sizes: (g, 0, 0)),
            ],
            out_specs=pl.BlockSpec((mp, np_), lambda g, sizes: (0, 0)),
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=48 * 1024 * 1024,
        ),
        cost_estimate=pl.CostEstimate(
            flops=2 * m * k * n,
            bytes_accessed=lhs.size * 2 + rhs.size * 2 + mp * np_ * 4,
            transcendentals=0,
        ),
        **({} if on_tpu else {"interpret": pltpu.InterpretParams()}),
    )(group_sizes, lhs, rhs)

    if (mp, np_) != (m, n):
        out = out[:m, :n]
    return out

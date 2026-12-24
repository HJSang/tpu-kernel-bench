"""Grouped matmul (MegaBlocks-style) with large tiles: one grid step per (m-tile, group) visit."""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _kernel(tiles_ref, groups_ref, starts_ref, ends_ref, valid_ref,
            lhs_ref, rhs_ref, out_ref, *, tm):
    v = pl.program_id(0)

    @pl.when(valid_ref[v] != 0)
    def _():
        acc = jnp.dot(lhs_ref[...], rhs_ref[0], preferred_element_type=jnp.float32)
        rows = tiles_ref[v] * tm + jax.lax.broadcasted_iota(jnp.int32, (tm, 1), 0)
        mask = (rows >= starts_ref[v]) & (rows < ends_ref[v])
        out_ref[...] = jnp.where(mask, acc, out_ref[...])


def _metadata(group_sizes, m, tm, num_visits):
    sizes = group_sizes.astype(jnp.int32)
    ends = jnp.cumsum(sizes)
    starts = ends - sizes
    first = starts // tm
    last = (ends - 1) // tm
    cnt = jnp.where(sizes > 0, last - first + 1, 0)
    cum = jnp.cumsum(cnt)
    cum_ex = cum - cnt
    total = cum[-1]
    v = jnp.arange(num_visits, dtype=jnp.int32)
    vv = jnp.minimum(v, total - 1)
    g = jnp.sum((cum[None, :] <= vv[:, None]).astype(jnp.int32), axis=1)
    g = jnp.minimum(g, sizes.shape[0] - 1)
    tiles = first[g] + vv - cum_ex[g]
    valid = (v < total).astype(jnp.int32)
    return tiles, g, starts[g], ends[g], valid


def run(lhs, rhs, group_sizes):
    m, k = lhs.shape
    num_groups, _, n = rhs.shape
    tm = 256 if m % 256 == 0 else 128
    if m % tm:
        tm = m
    num_tiles = m // tm
    num_visits = num_tiles + num_groups - 1
    meta = _metadata(group_sizes, m, tm, num_visits)

    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=5,
        grid=(num_visits,),
        in_specs=[
            pl.BlockSpec((tm, k), lambda v, t, g, s, e, ok: (t[v], 0)),
            pl.BlockSpec((1, k, n), lambda v, t, g, s, e, ok: (g[v], 0, 0)),
        ],
        out_specs=pl.BlockSpec((tm, n), lambda v, t, g, s, e, ok: (t[v], 0)),
    )
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        functools.partial(_kernel, tm=tm),
        grid_spec=grid_spec,
        out_shape=jax.ShapeDtypeStruct((m, n), jnp.float32),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=48 * 1024 * 1024,
        ),
        **kwargs,
    )(*meta, lhs, rhs)

"""Fused target log-probabilities and analytic log-softmax pullback on TPU."""

import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


_ROWS = 8
_LANES = 128


def _kernel(ids_ref, x_ref, g_ref, lp_ref, dx_ref):
    # One complete group of eight rows stays on chip for all three loops.
    # Carry independent partials across iterations to postpone the horizontal
    # reductions until the end of each pass.
    width = x_ref.shape[1]
    chunk = min(width, 32 * _LANES)
    count, tail = divmod(width, chunk)
    end = count * chunk

    def max_step(i, partial):
        return jnp.maximum(partial, x_ref[:, pl.ds(i * chunk, chunk)])

    peaks = lax.fori_loop(1, count, max_step, x_ref[:, :chunk])
    if tail:
        peaks = jnp.concatenate((peaks, x_ref[:, end:]), axis=1)
    peak = jnp.max(peaks, axis=1, keepdims=True)

    # The output block doubles as temporary space for the unnormalized
    # probabilities. Only the final scaled values are sent to HBM.
    def exp_step(i, partial):
        cols = pl.ds(i * chunk, chunk)
        weights = jnp.exp(x_ref[:, cols] - peak)
        dx_ref[:, cols] = weights
        return partial + weights

    sums = lax.fori_loop(0, count, exp_step, jnp.zeros((_ROWS, chunk), jnp.float32))
    if tail:
        last = jnp.exp(x_ref[:, end:] - peak)
        dx_ref[:, end:] = last
        sums = jnp.concatenate((sums, last), axis=1)
    tile_shape = (_ROWS, _LANES)
    denom = jnp.broadcast_to(jnp.sum(sums, axis=1, keepdims=True), tile_shape)
    g = g_ref[...]
    scale = -g / denom

    def scale_step(i, _):
        cols = pl.ds(i * chunk, chunk)
        dx_ref[:, cols] = dx_ref[:, cols] * jnp.tile(scale, (1, chunk // _LANES))

    lax.fori_loop(0, count, scale_step, None)
    if tail:
        dx_ref[:, end:] = dx_ref[:, end:] * jnp.tile(scale, (1, tail // _LANES))

    # Each SMEM token id addresses just one native vector tile. Accumulate
    # one logit per row and patch that same entry of the dense gradient.
    # Sequential read/modify/write also handles multiple ids in one tile.
    positions = (lax.broadcasted_iota(jnp.int32, tile_shape, 0) * _LANES
                 + lax.broadcasted_iota(jnp.int32, tile_shape, 1))
    selected = jnp.zeros(tile_shape, jnp.float32)
    for row in range(_ROWS):
        token = ids_ref[pl.program_id(0) * _ROWS + row]
        cols = pl.ds((token >> 7) * _LANES, _LANES)
        match = positions == (row * _LANES + (token & (_LANES - 1)))
        selected = jnp.where(match, x_ref[:, cols], selected)
        dx_ref[:, cols] = dx_ref[:, cols] + jnp.where(match, g, 0.0)

    target = jnp.sum(selected, axis=1, keepdims=True)
    lp_ref[...] = (target - peak) - jnp.log(denom)


def run(logits, token_ids, dlogprob):
    m, vocab = logits.shape
    pad = -vocab % _LANES
    if pad:
        logits = jnp.pad(logits, ((0, 0), (0, pad)), constant_values=-jnp.inf)

    def rows(i, ids):
        return i, 0

    wide = pl.BlockSpec((_ROWS, vocab + pad), rows)
    narrow = pl.BlockSpec((_ROWS, _LANES), rows)
    logprob, dlogits = pl.pallas_call(
        _kernel,
        out_shape=(jax.ShapeDtypeStruct((m, _LANES), jnp.float32),
                   jax.ShapeDtypeStruct(logits.shape, jnp.float32)),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(m // _ROWS,),
            in_specs=[wide, narrow],
            out_specs=(narrow, wide),
        ),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else False,
    )(token_ids, logits, jnp.broadcast_to(dlogprob[:, None], (m, _LANES)))
    return logprob[:, 0], dlogits[:, :vocab]

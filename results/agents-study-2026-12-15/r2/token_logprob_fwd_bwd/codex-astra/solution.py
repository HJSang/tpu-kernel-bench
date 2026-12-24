"""Fused FP32 target log-probabilities and logit gradients."""

import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


_ROWS = 8
_LANES = 128


def _kernel(ids_ref, x_ref, g_ref, lp_ref, dx_ref):
    # The block contains whole rows. Strip-mine them in VMEM, keeping
    # independent accumulators for each column of the strip.
    vocab = x_ref.shape[1]
    width = min(vocab, 16 * _LANES)
    steps, tail = divmod(vocab, width)
    # Give the vector pipeline two strips of independent loads at a
    # time without increasing the number of loop-carried accumulators.
    unroll = 2 if steps >= 3 else 1

    def max_step(i, acc):
        return jnp.maximum(acc, x_ref[:, pl.ds(i * width, width)])

    maxima = lax.fori_loop(1, steps, max_step, x_ref[:, :width], unroll=unroll)
    peak = jnp.max(maxima, axis=1, keepdims=True)
    if tail:
        last = pl.ds(steps * width, tail)
        peak = jnp.maximum(peak, jnp.max(x_ref[:, last], axis=1, keepdims=True))

    # Use the output block to hold unnormalized probabilities until we
    # know the sum. Only the finished gradient leaves VMEM.
    def exp_step(i, acc):
        cols = pl.ds(i * width, width)
        weights = jnp.exp(x_ref[:, cols] - peak)
        dx_ref[:, cols] = weights
        return acc + weights

    sums = lax.fori_loop(0, steps, exp_step, jnp.zeros_like(maxima), unroll=unroll)
    total = jnp.sum(sums, axis=1, keepdims=True)
    if tail:
        weights = jnp.exp(x_ref[:, last] - peak)
        dx_ref[:, last] = weights
        total += jnp.sum(weights, axis=1, keepdims=True)

    g = g_ref[...]
    scale = -g / total

    def scale_step(i, _):
        cols = pl.ds(i * width, width)
        dx_ref[:, cols] = dx_ref[:, cols] * jnp.tile(scale, (1, width // _LANES))

    lax.fori_loop(0, steps, scale_step, None, unroll=unroll)
    if tail:
        dx_ref[:, last] = dx_ref[:, last] * jnp.tile(scale, (1, tail // _LANES))

    # The SMEM ids address one aligned vector per row. Restrict each
    # read-modify-write to that row and lane, even for coincident ids.
    shape = (_ROWS, _LANES)
    rows = lax.broadcasted_iota(jnp.int32, shape, 0)
    lanes = lax.broadcasted_iota(jnp.int32, shape, 1)
    target = jnp.zeros(shape, jnp.float32)
    for row in range(_ROWS):
        token = ids_ref[pl.program_id(0) * _ROWS + row]
        cols = pl.ds((token >> 7) * _LANES, _LANES)
        mask = (rows == row) & (lanes == (token & (_LANES - 1)))
        target = jnp.where(mask, x_ref[:, cols], target)
        grad = dx_ref[:, cols]
        dx_ref[:, cols] = jnp.where(mask, grad + g, grad)

    picked = jnp.sum(target, axis=1, keepdims=True)
    lp_ref[...] = jnp.broadcast_to((picked - peak) - jnp.log(total), shape)


def run(logits, token_ids, dlogprob):
    m, vocab = logits.shape
    padding = -vocab % _LANES
    if padding:
        logits = jnp.pad(logits, ((0, 0), (0, padding)), constant_values=-jnp.inf)

    def block(width):
        return pl.BlockSpec((_ROWS, width), lambda i, ids: (i, 0))

    full = block(logits.shape[1])
    row = block(_LANES)
    lp, dx = pl.pallas_call(
        _kernel,
        out_shape=(
            jax.ShapeDtypeStruct((m, _LANES), jnp.float32),
            jax.ShapeDtypeStruct(logits.shape, jnp.float32),
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(m // _ROWS,),
            in_specs=[full, row],
            out_specs=(row, full),
        ),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else False,
        name="token_logprob_vjp",
    )(token_ids, logits, jnp.broadcast_to(dlogprob[:, None], (m, _LANES)))
    return lp[:, 0], dx[:, :vocab]

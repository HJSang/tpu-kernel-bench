"""Target log probabilities and their analytic VJP on groups of eight rows."""

import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


_ROWS = 8
_LANES = 128
_LANE_BITS = _LANES.bit_length() - 1


def _kernel(ids_ref, x_ref, g_ref, logp_ref, dx_ref):
    # Each iteration works on several independent vector registers. Defer
    # cross-lane reductions until the end of each pass over the vocabulary.
    rows, vocab = x_ref.shape
    width = min(vocab, 16 * _LANES)
    blocks, tail = divmod(vocab, width)
    end = pl.ds(blocks * width, tail)

    def reduce_max(i, acc):
        return jnp.maximum(acc, x_ref[:, pl.ds(i * width, width)])

    maxima = lax.fori_loop(1, blocks, reduce_max, x_ref[:, :width])
    peak = jnp.max(maxima, axis=1, keepdims=True)
    if tail:
        peak = jnp.maximum(peak, jnp.max(x_ref[:, end], axis=1, keepdims=True))

    # Use the output tile in VMEM as temporary storage for the numerators.
    def numerators(cols):
        e = jnp.exp(x_ref[:, cols] - peak)
        dx_ref[:, cols] = e
        return e

    def accumulate(i, acc):
        return acc + numerators(pl.ds(i * width, width))

    sums = lax.fori_loop(1, blocks, accumulate, numerators(pl.ds(0, width)))
    total = jnp.sum(sums, axis=1, keepdims=True)
    if tail:
        total += jnp.sum(numerators(end), axis=1, keepdims=True)

    g = g_ref[...]
    scale = -g / total

    def normalize(i, _):
        cols = pl.ds(i * width, width)
        dx_ref[:, cols] = dx_ref[:, cols] * jnp.tile(scale, (1, width // _LANES))

    lax.fori_loop(0, blocks, normalize, None)
    if tail:
        dx_ref[:, end] = dx_ref[:, end] * jnp.tile(scale, (1, tail // _LANES))

    # Only visit the vector containing each target. Even if several rows
    # address the same vector, each update touches a different sublane.
    tile = (rows, _LANES)
    offset = (
        lax.broadcasted_iota(jnp.int32, tile, 0) * _LANES
        + lax.broadcasted_iota(jnp.int32, tile, 1)
    )
    target = jnp.zeros(tile, jnp.float32)
    for r in range(rows):
        token = ids_ref[pl.program_id(0) * rows + r]
        cols = pl.ds((token >> _LANE_BITS) * _LANES, _LANES)
        match = offset == r * _LANES + (token & (_LANES - 1))
        target = jnp.where(match, x_ref[:, cols], target)
        dx_ref[:, cols] = dx_ref[:, cols] + jnp.where(match, g, 0.0)

    value = jnp.sum(target, axis=1, keepdims=True)
    logp_ref[...] = jnp.broadcast_to((value - peak) - jnp.log(total), tile)


def run(logits, token_ids, dlogprob):
    m, vocab = logits.shape
    extra_rows = (-m) % _ROWS
    if extra_rows:
        logits = jnp.pad(logits, ((0, extra_rows), (0, 0)))
        token_ids = jnp.pad(token_ids, (0, extra_rows))
        dlogprob = jnp.pad(dlogprob, (0, extra_rows))
    padding = (-vocab) % _LANES
    if padding:
        logits = jnp.pad(logits, ((0, 0), (0, padding)), constant_values=-jnp.inf)

    # Double buffering both matrices and both row vectors takes at most
    # 4 * 8 * (248320 + 128) * 4 bytes on the benchmark shapes.
    matrix = pl.BlockSpec((_ROWS, logits.shape[1]), lambda i, ids: (i, 0))
    vector = pl.BlockSpec((_ROWS, _LANES), lambda i, ids: (i, 0))
    grid = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1,
        grid=(logits.shape[0] // _ROWS,),
        in_specs=[matrix, vector],
        out_specs=[vector, matrix],
    )
    g = jnp.broadcast_to(dlogprob[:, None], (logits.shape[0], _LANES))
    logp, dx = pl.pallas_call(
        _kernel,
        out_shape=(
            jax.ShapeDtypeStruct(g.shape, g.dtype),
            jax.ShapeDtypeStruct(logits.shape, logits.dtype),
        ),
        grid_spec=grid,
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else False,
    )(token_ids, logits, g)
    return logp[:m, 0], dx[:m, :vocab]

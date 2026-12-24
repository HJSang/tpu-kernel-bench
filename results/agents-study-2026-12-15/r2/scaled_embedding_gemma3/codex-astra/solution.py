"""Scaled Gemma 3 token lookup on TPU."""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


_SCALE = 73.5
_ROWS = 8


def _decode_kernel(ids, table, out, pairs, ready):
    # Each pair of adjacent rows shares a 32-bit word per column. DMA the
    # aligned pairs directly into consecutive positions in the VMEM tile.
    # Issue the whole batch before waiting, with one semaphore per tile.
    reads = []
    for tile in range(out.shape[0] // _ROWS):
        group = []
        for lane in range(_ROWS):
            i = tile * _ROWS + lane
            group.append(pltpu.async_copy(
                table.at[pl.ds(ids[i] & -2, 2), :],
                pairs.at[pl.ds(2 * i, 2), :],
                ready.at[tile],
            ))
        reads.append(group)

    row = jax.lax.broadcasted_iota(jnp.int32, (_ROWS, out.shape[1]), 0)
    for tile, group in enumerate(reads):
        start = tile * _ROWS
        # Distribute eight scalar parity bits across the vector sublanes.
        parity = jnp.int32(0)
        for lane in range(_ROWS):
            parity |= (ids[start + lane] & 1) << lane
        shift = ((~parity >> row) & 1).astype(jnp.uint32) * 16

        for read in group:
            read.wait()
        block = pairs[pl.ds(2 * start, 2 * _ROWS), :]
        words = pltpu.bitcast(block, jnp.uint32)
        # Move the desired bf16 into the high half of an f32, then clear
        # the low half. This is an exact conversion for either row.
        bits = (words << shift) & jnp.uint32(0xFFFF0000)
        values = jax.lax.bitcast_convert_type(bits, jnp.float32)
        out[pl.ds(start, _ROWS), :] = (values * _SCALE).astype(jnp.bfloat16)


def run(embedding, ids):
    n = ids.shape[0]
    vocab, width = embedding.shape
    if n != 64 or vocab % 2 or width % 128:
        # Keep XLA's SparseCore gather for prefill and handle short tails.
        return embedding[ids] * jnp.asarray(_SCALE, dtype=jnp.bfloat16)

    return pl.pallas_call(
        _decode_kernel,
        out_shape=jax.ShapeDtypeStruct((n, width), embedding.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(),
            in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
            out_specs=pl.BlockSpec(),
            scratch_shapes=(
                pltpu.VMEM((2 * n, width), embedding.dtype),
                pltpu.SemaphoreType.DMA((n // _ROWS,)),
            ),
        ),
        # Valid token IDs and an even vocabulary keep both rows in bounds.
        compiler_params=pltpu.CompilerParams(disable_bounds_checks=True),
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else False,
    )(ids, embedding)

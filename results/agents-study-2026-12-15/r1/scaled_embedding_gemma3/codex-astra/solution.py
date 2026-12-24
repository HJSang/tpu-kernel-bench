"""Gemma 3 scaled embeddings, with a fused TPU kernel for batch-64 decode."""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


_SCALE = 73.5  # The model rounds sqrt(5376) to bf16 before multiplying.
_ROWS = 8


def _decode_kernel(ids, table, out, pairs, ready, scaled, written):
    groups, _, width = pairs.shape

    # Each 32-bit word in the tiled table contains two adjacent bf16 rows.
    # One strided DMA per token places its pair in one vector sublane.
    for g in range(groups):
        for i in range(_ROWS):
            row = ids[g * _ROWS + i]
            pltpu.async_copy(
                table.at[pl.ds(row & -2, 2), :],
                pairs.at[g, pl.ds(2 * i, 2), :],
                ready.at[g],
            )

    sublane = jax.lax.broadcasted_iota(jnp.int32, (_ROWS, 128), 0)
    for g in range(groups):
        start = g * _ROWS
        # Build one shift vector for all 42 column tiles. Even IDs select
        # the low half (shift by 16), odd IDs the high half (shift by 0).
        row_ids = jnp.full((_ROWS, 128), ids[start], jnp.int32)
        for i in range(1, _ROWS):
            row_ids = jnp.where(sublane == i, ids[start + i], row_ids)
        shift = (~row_ids & 1) << 4

        # Wait for exactly this group's combined byte count on its semaphore.
        block = pairs.at[g]
        pltpu.make_async_copy(block, block, ready.at[g]).wait()
        words = pltpu.bitcast(pairs[g, :, :], jnp.int32)
        bits = (words << jnp.tile(shift, (1, width // 128))) & -65536
        values = jax.lax.bitcast_convert_type(bits, jnp.float32)
        scaled[g, :, :] = (values * _SCALE).astype(jnp.bfloat16)
        pltpu.async_copy(scaled.at[g], out.at[pl.ds(start, _ROWS), :], written)

    pltpu.make_async_copy(out, out, written).wait()


def run(embedding, ids):
    vocab, width = embedding.shape
    tokens = ids.shape[0]
    if tokens != 64 or vocab % 8 or width % 128 or embedding.dtype != jnp.bfloat16:
        return embedding[ids] * jnp.asarray(_SCALE, dtype=jnp.bfloat16)

    # Normalize once before scalar prefetch. Since vocab is even, both rows
    # in every aligned pair are in bounds, including for the last token ID.
    ids = jnp.clip(jnp.where(ids < 0, ids + vocab, ids), 0, vocab - 1)
    groups = tokens // _ROWS
    grid = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1,
        grid=(),
        in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
        out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
        scratch_shapes=(
            pltpu.VMEM((groups, 2 * _ROWS, width), embedding.dtype),
            pltpu.SemaphoreType.DMA((groups,)),
            pltpu.VMEM((groups, _ROWS, width), embedding.dtype),
            pltpu.SemaphoreType.DMA,
        ),
    )
    return pl.pallas_call(
        _decode_kernel,
        grid_spec=grid,
        out_shape=jax.ShapeDtypeStruct((tokens, width), embedding.dtype),
        compiler_params=pltpu.CompilerParams(disable_bounds_checks=True),
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else False,
    )(ids, embedding)

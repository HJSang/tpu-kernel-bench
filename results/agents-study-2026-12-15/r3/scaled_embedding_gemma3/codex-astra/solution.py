"""Gemma 3 scaled token embedding for TPU v7x."""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


_SCALE = 73.5  # The model rounds sqrt(5376) to bf16 before scaling.
_GROUP = 8


def _decode(ids_smem, table, ids_vmem, out, pairs, ready):
    # One DMA per ID. In the TPU table layout, consecutive even/odd rows
    # share a 32-bit word at each column. Keep the pairs packed in VMEM.
    tokens = ids_smem.shape[0]
    for i in range(tokens):
        first = jnp.clip(ids_smem[i], 0, table.shape[0] - 1) & -2
        pltpu.make_async_copy(
            table.at[pl.ds(first, 2), :],
            pairs.at[2 * i : 2 * i + 2, :],
            ready.at[i // _GROUP],
        ).start()

    # Even rows occupy the low half. Move the selected bf16 into the
    # high half of an fp32 word and clear the other bits for exact widening.
    shift = ((~ids_vmem[...]) & 1).reshape(tokens, 1) << 4
    for i in range(0, tokens, _GROUP):
        rows = slice(i, i + _GROUP)
        block = pairs.at[2 * i : 2 * (i + _GROUP), :]
        # Wait for this group's total byte count while later DMAs proceed.
        pltpu.make_async_copy(block, block, ready.at[i // _GROUP]).wait()
        packed = pltpu.bitcast(block[...], jnp.int32)
        bits = (packed << shift[rows, :]) & -65536
        values = jax.lax.bitcast_convert_type(bits, jnp.float32)
        out[rows, :] = (values * _SCALE).astype(jnp.bfloat16)


def run(embedding, ids):
    vocab, width = embedding.shape
    tokens = ids.shape[0]
    if tokens != 64 or vocab % 2 or width % 128:
        # Keep XLA's full-row gather, including SparseCore offload for prefill.
        rows = embedding.at[ids].get(mode="promise_in_bounds", wrap_negative_indices=False)
        return rows * jnp.bfloat16(_SCALE)

    # The IDs serve both scalar DMA addressing and vector half selection.
    opts = {} if jax.default_backend() == "tpu" else {"interpret": pltpu.InterpretParams()}
    return pl.pallas_call(
        _decode,
        out_shape=jax.ShapeDtypeStruct((tokens, width), embedding.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(1,),
            in_specs=(pl.BlockSpec(memory_space=pltpu.HBM), pl.BlockSpec()),
            out_specs=pl.BlockSpec(),
            scratch_shapes=(
                pltpu.VMEM((2 * tokens, width), embedding.dtype),
                pltpu.SemaphoreType.DMA((tokens // _GROUP,)),
            ),
        ),
        # Each dynamic DMA start is clamped and aligned to an in-bounds pair.
        compiler_params=pltpu.CompilerParams(disable_bounds_checks=True),
        **opts,
    )(ids, embedding, ids)

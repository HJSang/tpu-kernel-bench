"""Gate-first tanh GELU with a streaming Pallas kernel for 64-token decode."""

import math

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _decode(src, dst, inputs, outputs, reads, writes):
    tiles, rows, width = outputs.shape

    def load_tile(i):
        return pltpu.make_async_copy(
            src.at[pl.ds(i * rows, rows), :], inputs.at[i], reads.at[i]
        )

    def store_tile(i):
        return pltpu.make_async_copy(
            outputs.at[i], dst.at[pl.ds(i * rows, rows), :], writes.at[i]
        )

    # Each tile has its own VMEM slots. Queue contiguous reads up front
    # and wait only for the tile being consumed.
    for i in range(tiles):
        load_tile(i).start()

    @pl.loop(0, tiles)
    def step(i):
        load_tile(i).wait()
        x = inputs[i, :, :width].astype(jnp.float32)
        up = inputs[i, :, width:]
        c = math.sqrt(2.0 / math.pi)
        z = x * (c + (c * 0.044715) * (x * x))
        gelu = (0.5 * x) * (1.0 + jnp.tanh(z))
        outputs[i, ...] = gelu.astype(jnp.bfloat16) * up
        store_tile(i).start()

    for i in range(tiles):
        store_tile(i).wait()


def run(gate_up):
    tokens, channels = gate_up.shape
    if tokens != 64:
        gate, up = jnp.split(gate_up, 2, axis=-1)
        gelu = jax.nn.gelu(gate.astype(jnp.float32), approximate=True)
        return gelu.astype(jnp.bfloat16) * up

    rows = 8
    tiles = tokens // rows
    width = channels // 2
    dtype = gate_up.dtype
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    # Keep the input in HBM so XLA doesn't stage the entire batch before
    # the kernel can begin. The two VMEM arrays together take 7.875 MiB.
    gate_up = pltpu.with_memory_space_constraint(gate_up, pltpu.HBM)
    return pl.pallas_call(
        _decode,
        out_shape=jax.ShapeDtypeStruct((tokens, width), dtype),
        in_specs=[hbm],
        out_specs=hbm,
        scratch_shapes=(
            pltpu.VMEM((tiles, rows, channels), dtype),
            pltpu.VMEM((tiles, rows, width), dtype),
            pltpu.SemaphoreType.DMA((tiles,)),
            pltpu.SemaphoreType.DMA((tiles,)),
        ),
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else False,
    )(gate_up)

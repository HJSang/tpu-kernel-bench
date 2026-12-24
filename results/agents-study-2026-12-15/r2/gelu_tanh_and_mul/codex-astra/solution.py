"""Gate-first GELU-tanh with a streamed decode kernel for TPU."""

import math

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _decode(x_hbm, y_hbm, x_tiles, y_tiles, read_sems, write_sems):
    count, rows, width = y_tiles.shape

    # Each full-width strip is contiguous in HBM and owns its VMEM until
    # the kernel finishes. Issue all the reads before waiting on the first.
    reads = []
    for i in range(count):
        src = x_hbm.at[pl.ds(i * rows, rows), :]
        reads.append(pltpu.async_copy(src, x_tiles.at[i, :, :], read_sems.at[i]))

    writes = []
    for i in range(count):
        reads[i].wait()
        x = x_tiles[i, :, :width].astype(jnp.float32)
        up = x_tiles[i, :, width:]

        # (1 + tanh(z)) / 2 = sigmoid(2z). Fold the scale into both
        # coefficients of the cubic so the gate stays in float32 throughout.
        c = 2.0 * math.sqrt(2.0 / math.pi)
        arg = x * (c + (c * 0.044715) * (x * x))
        activation = (x * jax.lax.logistic(arg)).astype(jnp.bfloat16)
        y_tiles[i, :, :] = activation * up

        dst = y_hbm.at[pl.ds(i * rows, rows), :]
        writes.append(pltpu.async_copy(y_tiles.at[i, :, :], dst, write_sems.at[i]))

    for transfer in writes:
        transfer.wait()


def run(gate_up):
    tokens, cols = gate_up.shape
    rows = min(8, tokens)
    if not tokens or tokens > 64 or tokens % rows:
        gate, up = jnp.split(gate_up, 2, axis=-1)
        activation = jax.nn.gelu(gate.astype(jnp.float32), approximate=True)
        return activation.astype(jnp.bfloat16) * up

    count = tokens // rows
    width = cols // 2
    dtype = gate_up.dtype
    # Keep XLA from staging the entire input ahead of our first DMA.
    gate_up = pltpu.with_memory_space_constraint(gate_up, pltpu.HBM)
    return pl.pallas_call(
        _decode,
        out_shape=jax.ShapeDtypeStruct((tokens, width), dtype),
        in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
        out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
        scratch_shapes=(
            pltpu.VMEM((count, rows, cols), dtype),
            pltpu.VMEM((count, rows, width), dtype),
            pltpu.SemaphoreType.DMA((count,)),
            pltpu.SemaphoreType.DMA((count,)),
        ),
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else False,
    )(gate_up)

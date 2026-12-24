"""Packed gate-first SwiGLU for TPU v7x."""

import math

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _decode_kernel(x_ref, out_ref, x_tiles, out_tiles, read_sems, write_sems):
    count, rows, width = out_tiles.shape
    # Each transfer covers complete packed rows. The leading VMEM dimension
    # gives each in-flight transfer its own eight-row tile.
    slices = [pl.ds(i * rows, rows) for i in range(count)]
    reads = [
        pltpu.async_copy(x_ref.at[s, :], x_tiles.at[i], read_sems.at[i])
        for i, s in enumerate(slices)
    ]

    writes = []
    for i, s in enumerate(slices):
        reads[i].wait()
        gate = x_tiles[i, :, :width].astype(jnp.float32)
        up = x_tiles[i, :, width:]
        # Fold the sign into the scale for the TPU's base-two exponential.
        denom = 1.0 + jnp.exp2(gate * -math.log2(math.e))
        silu = gate * pltpu.reciprocal(denom)
        out_tiles[i, :, :] = silu.astype(jnp.bfloat16) * up
        writes.append(
            pltpu.async_copy(out_tiles.at[i], out_ref.at[s, :], write_sems.at[i])
        )
    for write in writes:
        write.wait()


def _decode(gate_up):
    tokens, packed = gate_up.shape
    width = packed // 2
    rows = 8
    count = tokens // rows
    dtype = gate_up.dtype
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    # Keep XLA from staging the entire input before our first tile can run.
    gate_up = pltpu.with_memory_space_constraint(gate_up, pltpu.HBM)
    return pl.pallas_call(
        _decode_kernel,
        in_specs=[hbm],
        out_specs=hbm,
        out_shape=jax.ShapeDtypeStruct((tokens, width), dtype),
        scratch_shapes=(
            pltpu.VMEM((count, rows, packed), dtype),
            pltpu.VMEM((count, rows, width), dtype),
            pltpu.SemaphoreType.DMA((count,)),
            pltpu.SemaphoreType.DMA((count,)),
        ),
        interpret=False if jax.default_backend() == "tpu" else pltpu.InterpretParams(),
    )(gate_up)


def run(gate_up):
    if gate_up.shape == (64, 19456):
        return _decode(gate_up)

    # XLA's fused prefill kernel already runs near HBM bandwidth.
    gate, up = jnp.split(gate_up, 2, axis=1)
    return jax.nn.silu(gate.astype(jnp.float32)).astype(jnp.bfloat16) * up

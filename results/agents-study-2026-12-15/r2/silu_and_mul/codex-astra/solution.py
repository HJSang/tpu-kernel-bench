"""Packed gate-first SwiGLU on a single TPU TensorCore."""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _activate(gate, up):
    silu = jax.nn.silu(gate.astype(jnp.float32))
    return silu.astype(jnp.bfloat16) * up


def _decode(gate_up):
    tokens, packed = gate_up.shape
    width = packed // 2
    rows = 8
    count = tokens // rows

    def kernel(src, dst, x, y, read_sem, write_sem):
        # Each DMA brings in both projections for a contiguous group of rows.
        blocks = [pl.ds(i * rows, rows) for i in range(count)]
        reads = [
            pltpu.async_copy(src.at[r, :], x.at[i], read_sem.at[i])
            for i, r in enumerate(blocks)
        ]
        writes = []
        for i, r in enumerate(blocks):
            reads[i].wait()
            y[i, :, :] = _activate(x[i, :, :width], x[i, :, width:])
            writes.append(pltpu.async_copy(y.at[i], dst.at[r, :], write_sem.at[i]))
        for write in writes:
            write.wait()

    # Separate the block dimension to keep the 8x128 tiling in VMEM.
    # All input and output blocks together occupy 3.5625 MiB.
    dtype = gate_up.dtype
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    call = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((tokens, width), dtype),
        in_specs=[hbm],
        out_specs=hbm,
        scratch_shapes=(
            pltpu.VMEM((count, rows, packed), dtype),
            pltpu.VMEM((count, rows, width), dtype),
            pltpu.SemaphoreType.DMA((count,)),
            pltpu.SemaphoreType.DMA((count,)),
        ),
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else False,
    )
    # Keep XLA from staging the entire input before the first block can run.
    return call(pltpu.with_memory_space_constraint(gate_up, pltpu.HBM))


def run(gate_up):
    if gate_up.shape == (64, 19456) and gate_up.dtype == jnp.bfloat16:
        return _decode(gate_up)
    gate, up = jnp.split(gate_up, 2, axis=1)
    return _activate(gate, up)

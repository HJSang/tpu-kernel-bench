"""Gemma 3 tanh GELU with a streaming TPU kernel for short batches."""

import math

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _gelu_mul(gate, up):
    x = gate.astype(jnp.float32)
    c = math.sqrt(2.0 / math.pi)
    # Factor out x and fold the cubic coefficient into a scalar constant.
    arg = x * (c + (c * 0.044715) * (x * x))
    activation = x * (0.5 + 0.5 * jnp.tanh(arg))
    return activation.astype(jnp.bfloat16) * up


def _decode(gate_up):
    tokens, width = gate_up.shape
    hidden = width // 2
    rows = 8
    blocks = tokens // rows
    dtype = gate_up.dtype

    def kernel(x_ref, y_ref, x_buf, y_buf, read_sem, write_sem):
        # A separate leading block axis keeps the VMEM tiles eight rows high.
        # Queue every read now, but wait only on the block being processed.
        reads = []
        for i in range(blocks):
            span = pl.ds(i * rows, rows)
            reads.append(pltpu.async_copy(x_ref.at[span], x_buf.at[i], read_sem.at[i]))

        writes = []
        for i in range(blocks):
            reads[i].wait()
            y_buf[i, :, :] = _gelu_mul(x_buf[i, :, :hidden], x_buf[i, :, hidden:])
            span = pl.ds(i * rows, rows)
            writes.append(pltpu.async_copy(y_buf.at[i], y_ref.at[span], write_sem.at[i]))

        for transfer in writes:
            transfer.wait()

    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    kwargs = {} if jax.default_backend() == "tpu" else {"interpret": pltpu.InterpretParams()}
    call = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((tokens, hidden), dtype),
        in_specs=[hbm],
        out_specs=hbm,
        scratch_shapes=(
            pltpu.VMEM((blocks, rows, width), dtype),
            pltpu.VMEM((blocks, rows, hidden), dtype),
            pltpu.SemaphoreType.DMA((blocks,)),
            pltpu.SemaphoreType.DMA((blocks,)),
        ),
        **kwargs,
    )
    # Avoid an XLA copy of the entire input into VMEM before the first DMA.
    return call(pltpu.with_memory_space_constraint(gate_up, pltpu.HBM))


def run(gate_up):
    tokens = gate_up.shape[0]
    if tokens <= 64 and tokens % 8 == 0:
        return _decode(gate_up)

    # XLA already streams large batches efficiently and handles partial rows.
    gate, up = jnp.split(gate_up, 2, axis=-1)
    activation = jax.nn.gelu(gate.astype(jnp.float32), approximate=True)
    return activation.astype(jnp.bfloat16) * up

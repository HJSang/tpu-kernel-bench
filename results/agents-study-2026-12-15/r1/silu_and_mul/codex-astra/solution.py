"""Packed SwiGLU for a single TPU TensorCore."""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _silu_mul(gate, up):
    return jax.nn.silu(gate.astype(jnp.float32)).astype(jnp.bfloat16) * up


def _decode(gate_up):
    tokens, packed = gate_up.shape
    width = packed // 2
    # Expose each group of eight full rows as one contiguous DMA. Both
    # reshapes are bitcasts in the TPU layout.
    rows = 8
    count = tokens // rows
    shape = (count, rows, width)
    gate_up = gate_up.reshape(count, rows, packed)
    dtype = gate_up.dtype

    def kernel(x_hbm, y_hbm, x, y, reads, writes):
        # The whole batch fits in VMEM. Queue every read before waiting
        # on the first, then issue writes as each group becomes ready.
        pending = [
            pltpu.async_copy(x_hbm.at[i], x.at[i], reads.at[i])
            for i in range(count)
        ]
        stores = []
        for i in range(count):
            pending[i].wait()
            y[i] = _silu_mul(x[i, :, :width], x[i, :, width:])
            stores.append(pltpu.async_copy(y.at[i], y_hbm.at[i], writes.at[i]))
        for store in stores:
            store.wait()

    options = {}
    if jax.default_backend() == "tpu":
        # Keep XLA from staging the entire input before the kernel runs.
        gate_up = pltpu.with_memory_space_constraint(gate_up, pltpu.HBM)
    else:
        options["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct(shape, dtype),
        in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
        out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
        scratch_shapes=(
            pltpu.VMEM(gate_up.shape, dtype),
            pltpu.VMEM(shape, dtype),
            pltpu.SemaphoreType.DMA((count,)),
            pltpu.SemaphoreType.DMA((count,)),
        ),
        **options,
    )(gate_up).reshape(tokens, width)


def run(gate_up):
    if gate_up.shape == (64, 19456):
        return _decode(gate_up)
    # XLA already pipelines the large prefill shapes near HBM bandwidth.
    gate, up = jnp.split(gate_up, 2, axis=1)
    return _silu_mul(gate, up)

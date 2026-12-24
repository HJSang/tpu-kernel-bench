"""Qwen3.5 RMSNorm with a streaming TPU kernel for prefill."""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


_EPS = 1e-6
_BLOCK = 128
_GROUP = 16
_SLOTS = 4


def _normalize_block(x_ref, out_ref, gain):
    width = x_ref.shape[1]

    def inv_rms(i):
        rows = pl.ds(i * _GROUP, _GROUP)
        # Accumulate four 128-column tiles independently for each set of
        # eight rows. Only the final sum needs a cross-lane reduction.
        part = x_ref[rows, :512].astype(jnp.float32)
        squares = part * part
        for col in range(512, width, 512):
            part = x_ref[rows, col:col + 512].astype(jnp.float32)
            squares = squares + part * part
        total = jnp.sum(squares, axis=1, keepdims=True)
        return jax.lax.rsqrt(total * (1.0 / width) + _EPS)

    def write_group(i, scale):
        rows = pl.ds(i * _GROUP, _GROUP)
        values = x_ref[rows, :].astype(jnp.float32)
        out_ref[rows, :] = ((values * scale) * gain).astype(jnp.bfloat16)

    # Keep the long reduction off the current output's dependency path.
    # Reread x from VMEM instead of keeping a full group live in registers.
    def step(i, scale):
        next_scale = inv_rms(i + 1)
        write_group(i, scale)
        return next_scale

    last = _BLOCK // _GROUP - 1
    last_scale = jax.lax.fori_loop(0, last, step, inv_rms(0))
    write_group(last, last_scale)


def _prefill_kernel(x_ref, weight_ref, out_ref, inputs, outputs, reads, writes):
    rows, width = x_ref.shape
    blocks = rows // _BLOCK

    def read(i):
        slot = i & (_SLOTS - 1)
        src = x_ref.at[pl.ds(i * _BLOCK, _BLOCK), :]
        return pltpu.make_async_copy(src, inputs.at[slot], reads.at[slot])

    def write(i):
        slot = i & (_SLOTS - 1)
        dst = out_ref.at[pl.ds(i * _BLOCK, _BLOCK), :]
        return pltpu.make_async_copy(outputs.at[slot], dst, writes.at[slot])

    for i in range(min(_SLOTS - 1, blocks)):
        read(i).start()

    gain = 1.0 + weight_ref[...].astype(jnp.float32)
    gain = jnp.broadcast_to(gain, (_GROUP, width))

    def process(i, _):
        slot = i & (_SLOTS - 1)
        ahead = i + (_SLOTS - 1)

        @pl.when(ahead < blocks)
        def prefetch():
            read(ahead).start()

        read(i).wait()

        @pl.when(i >= _SLOTS)
        def before_reuse():
            write(i - _SLOTS).wait()

        _normalize_block(inputs.at[slot], outputs.at[slot], gain)
        write(i).start()

    jax.lax.fori_loop(0, blocks, process, None)
    for i in range(max(0, blocks - _SLOTS), blocks):
        write(i).wait()


def _prefill(x, weight):
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    # Four input and four output slots consume 10 MiB total.
    buffers = pltpu.VMEM((_SLOTS, _BLOCK, x.shape[1]), x.dtype)
    semaphores = pltpu.SemaphoreType.DMA((_SLOTS,))
    return pl.pallas_call(
        _prefill_kernel,
        out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
        in_specs=[hbm, pl.BlockSpec()],
        out_specs=hbm,
        scratch_shapes=[buffers, buffers, semaphores, semaphores],
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else False,
    )(x, weight[None, :])


def run(x, weight):
    if x.shape == (8192, 5120):
        return _prefill(x, weight)

    xf = x.astype(jnp.float32)
    normed = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + _EPS)
    return (normed * (1.0 + weight.astype(jnp.float32))).astype(jnp.bfloat16)

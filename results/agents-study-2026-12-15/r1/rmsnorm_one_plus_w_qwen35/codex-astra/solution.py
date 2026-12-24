"""Qwen3.5 zero-centered RMSNorm on one TPU TensorCore."""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


_EPS = 1e-6
_ROWS = 512
_LANES = 128


def _kernel(x_ref, gain_ref, out_ref, scratch):
    width = x_ref.shape[1]
    gain = gain_ref[...]

    # Accumulate corresponding positions in 20 strips. The 32 x 256
    # partial sum lets the compiler use packed bf16 MACs with f32 sums.
    @pl.loop(0, _ROWS // 32)
    def accumulate(i):
        rows = pl.ds(i * 32, 32)
        x = x_ref[rows, :].astype(jnp.float32)
        strips = jnp.split(x, width // (2 * _LANES), axis=1)
        partial = sum(s * s for s in strips)
        lo, hi = jnp.split(partial, 2, axis=1)
        scratch[rows, :] = lo + hi

    # Batch the cross-lane reductions and rsqrts. Keep the result replicated
    # across lanes so each output tile can use it directly.
    ss = jnp.sum(scratch[...], axis=1, keepdims=True)
    inv = jax.lax.rsqrt(ss * (1.0 / width) + _EPS)
    scratch[...] = jnp.broadcast_to(inv, scratch.shape)

    @pl.loop(0, _ROWS // 64)
    def normalize(i):
        rows = pl.ds(i * 64, 64)
        scale = jnp.concatenate([scratch[rows, :]] * (width // _LANES), axis=1)
        x = x_ref[rows, :].astype(jnp.float32)
        out_ref[rows, :] = ((x * scale) * gain).astype(jnp.bfloat16)


def _prefill(x, weight):
    n, width = x.shape
    block = pl.BlockSpec((_ROWS, width), lambda i: (i, 0))
    gain = (1.0 + weight.astype(jnp.float32))[None, :]
    return pl.pallas_call(
        _kernel,
        grid=(n // _ROWS,),
        in_specs=[block, pl.BlockSpec((1, width), lambda i: (0, 0))],
        out_specs=block,
        out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
        scratch_shapes=[pltpu.VMEM((_ROWS, _LANES), jnp.float32)],
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else False,
    )(x, gain)


def run(x, weight):
    if x.shape[0] >= _ROWS and x.shape[0] % _ROWS == 0:
        return _prefill(x, weight)

    # Small batches fit in VMEM and have little work to overlap with DMA.
    xf = x.astype(jnp.float32)
    normed = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + _EPS)
    return (normed * (1.0 + weight.astype(jnp.float32))).astype(jnp.bfloat16)

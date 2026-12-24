"""Gemma 3 RMSNorm with a streaming TPU kernel for 128-wide heads."""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


EPS = 1e-6
_HEAD_DIM = 128
_BLOCK_ROWS = 4096


def _qk_kernel(x_ref, weight_ref, out_ref):
    scale = 1.0 + weight_ref[...].astype(jnp.float32)
    xf = x_ref[...].astype(jnp.float32)
    sum_sq = jnp.sum(xf * xf, axis=-1, keepdims=True)
    inv_rms = jax.lax.rsqrt(sum_sq * (1.0 / _HEAD_DIM) + EPS)
    out_ref[...] = (xf * inv_rms * scale).astype(jnp.bfloat16)


def _qk_norm(x, weight):
    # Let the kernel pipeline both transfers instead of staging the entire
    # input in VMEM before the first block. Each activation block is 1 MiB.
    x = pltpu.with_memory_space_constraint(x, pltpu.HBM)
    weight = pltpu.with_memory_space_constraint(weight[None, :], pltpu.HBM)
    rows = pl.BlockSpec((_BLOCK_ROWS, _HEAD_DIM), lambda i: (i, 0))
    scale = pl.BlockSpec((1, _HEAD_DIM), lambda i: (0, 0))
    return pl.pallas_call(
        _qk_kernel,
        out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
        grid=(x.shape[0] // _BLOCK_ROWS,),
        in_specs=(rows, scale),
        out_specs=rows,
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else False,
    )(x, weight)


def run(x, weight):
    rows, hidden = x.shape
    if hidden == _HEAD_DIM and rows % _BLOCK_ROWS == 0:
        return _qk_norm(x, weight)

    xf = x.astype(jnp.float32)
    normed = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return (normed * (1.0 + weight.astype(jnp.float32))).astype(jnp.bfloat16)

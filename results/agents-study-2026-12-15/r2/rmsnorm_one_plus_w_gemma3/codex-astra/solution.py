"""Gemma 3 RMSNorm with a tiled TPU kernel for 128-wide attention heads."""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


_BLOCK_ROWS = 2048
_HEAD_DIM = 128
_EPS = 1e-6


def _qk_kernel(x_ref, weight_ref, out_ref):
    scale = 1.0 + weight_ref[...].astype(jnp.float32)

    # Transpose whole 128 x 128 tiles in registers. Each lane then owns
    # one row, so reducing the squares doesn't require summing across lanes.
    for start in range(0, _BLOCK_ROWS, _HEAD_DIM):
        rows = slice(start, start + _HEAD_DIM)
        xt = x_ref[rows, :].astype(jnp.float32).T
        ss = jnp.sum(xt * xt, axis=0, keepdims=True)
        inv_rms = jax.lax.rsqrt(ss * (1.0 / _HEAD_DIM) + _EPS)
        normed = (xt * inv_rms).T
        out_ref[rows, :] = (normed * scale).astype(jnp.bfloat16)


def _qk_norm(x, weight):
    tile = pl.BlockSpec((_BLOCK_ROWS, _HEAD_DIM), lambda i: (i, 0))
    weights = pl.BlockSpec((1, _HEAD_DIM), lambda i: (0, 0))
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        _qk_kernel,
        out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
        grid=(x.shape[0] // _BLOCK_ROWS,),
        in_specs=(tile, weights),
        out_specs=tile,
        **kwargs,
    )(x, weight[None, :])


def run(x, weight):
    if x.shape[1] == _HEAD_DIM and x.shape[0] % _BLOCK_ROWS == 0:
        return _qk_norm(x, weight)

    xf = x.astype(jnp.float32)
    normed = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + _EPS)
    return (normed * (1.0 + weight.astype(jnp.float32))).astype(jnp.bfloat16)

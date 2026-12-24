"""Gemma 3 RMSNorm, with a tiled TPU path for 128-wide heads."""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


_EPS = 1e-6
_BLOCK_ROWS = 1024


def _qk_kernel(x_ref, weight_ref, out_ref):
    gain = 1.0 + weight_ref[...].astype(jnp.float32)
    for start in range(0, x_ref.shape[0], 128):
        rows = pl.ds(start, 128)
        # Put independent rows in the lanes. Each rsqrt now handles 128
        # heads, with no horizontal reduction across the 128 lanes.
        x = x_ref[rows, :].T.astype(jnp.float32)
        # Build four independent vector sums before reducing across sublanes.
        squares = (x * x).reshape(4, 32, 128)
        partial = jnp.sum(squares, axis=0)
        total = jnp.sum(partial, axis=0, keepdims=True)
        inv = jax.lax.rsqrt(total * (1.0 / 128) + _EPS)
        out_ref[rows, :] = ((x * inv).T * gain).astype(jnp.bfloat16)


def _qk_norm(x, weight):
    block = pl.BlockSpec((_BLOCK_ROWS, 128), lambda i: (i, 0))
    options = {}
    if jax.default_backend() != "tpu":
        options["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        _qk_kernel,
        out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
        grid=(x.shape[0] // _BLOCK_ROWS,),
        in_specs=(block, pl.BlockSpec((1, 128), lambda i: (0, 0))),
        out_specs=block,
        **options,
    )(x, weight[None, :])


def run(x, weight):
    if x.shape[1] == 128 and x.shape[0] % _BLOCK_ROWS == 0:
        return _qk_norm(x, weight)

    xf = x.astype(jnp.float32)
    normed = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + _EPS)
    return (normed * (1.0 + weight.astype(jnp.float32))).astype(jnp.bfloat16)

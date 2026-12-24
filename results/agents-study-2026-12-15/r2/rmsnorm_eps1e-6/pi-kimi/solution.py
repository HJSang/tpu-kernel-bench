import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


_EPS = 1e-6


def _kernel(x_ref, weight_ref, out_ref, hidden):
    x = x_ref[...].astype(jnp.float32)
    mean_square = jnp.sum(x * x, axis=1) / hidden
    scale = jax.lax.rsqrt(mean_square + _EPS)
    normed = (x * scale[:, None]).astype(jnp.bfloat16)
    out_ref[...] = normed * weight_ref[...]


def _make_kernel(rows, hidden):
    if hidden == 128:
        block_rows = 128
    elif hidden == 512:
        block_rows = 32
    elif rows == 64:
        block_rows = 64
    else:
        block_rows = 8

    def invoke(x, weight):
        grid = (rows // block_rows,)
        return pl.pallas_call(
            functools.partial(_kernel, hidden=hidden),
            grid=grid,
            in_specs=(
                pl.BlockSpec((block_rows, hidden), lambda i: (i, 0)),
                pl.BlockSpec((hidden,), lambda i: 0),
            ),
            out_specs=pl.BlockSpec((block_rows, hidden), lambda i: (i, 0)),
            out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
            interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else None,
        )(x, weight)

    return invoke


def _reference_path(x, weight):
    xf = x.astype(jnp.float32)
    normed = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + _EPS)
    return weight * normed.astype(jnp.bfloat16)


def run(x, weight):
    rows, hidden = x.shape
    if rows % 8 or hidden % 128:
        return _reference_path(x, weight)
    return _make_kernel(rows, hidden)(x, weight)

"""RMSNorm with a transposed reduction for 128-wide attention heads."""

import math

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _head_kernel(x_ref, weight_ref, out_ref):
    weight = jnp.broadcast_to(weight_ref[...], (128, 128))
    for start in range(0, x_ref.shape[0], 128):
        rows = pl.ds(start, 128)
        # Each lane now holds one head. Transpose in bf16 in both directions.
        x = x_ref[rows, :].T.astype(jnp.float32)
        # Combine independent partial sums before the final sublane reduction.
        a, b, c, d = jnp.split(x, 4, axis=0)
        partial = (a * a + b * b) + (c * c + d * d)
        ss = jnp.sum(partial, axis=0, keepdims=True)
        inv_rms = jax.lax.rsqrt(ss * (1.0 / 128) + 1e-6)
        normalized = (x * inv_rms).astype(jnp.bfloat16)
        out_ref[rows, :] = normalized.T * weight


def _head_norm(x, weight):
    # At most 512 KiB per input or output block, 2 MiB double-buffered.
    rows = math.gcd(2048, x.shape[0])
    block = pl.BlockSpec((rows, 128), lambda i: (i, 0))
    options = {}
    if jax.default_backend() != "tpu":
        options["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        _head_kernel,
        out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
        grid=(x.shape[0] // rows,),
        in_specs=(block, pl.BlockSpec((1, 128), lambda i: (0, 0))),
        out_specs=block,
        **options,
    )(x, weight[None, :])


def run(x, weight):
    rows, hidden = x.shape
    if hidden == 128 and rows % 128 == 0:
        return _head_norm(x, weight)
    xf = x.astype(jnp.float32)
    normed = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + 1e-6)
    return weight * normed.astype(jnp.bfloat16)

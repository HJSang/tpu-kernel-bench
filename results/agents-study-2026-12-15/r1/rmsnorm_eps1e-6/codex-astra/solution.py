"""RMSNorm with a transposed tile kernel for 128-wide attention heads."""

import math

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


EPS = 1e-6


def _head_kernel(x_ref, weight_ref, out_ref):
    weight = weight_ref[...]
    # Unroll independent tiles so transposes can overlap vector arithmetic.
    for start in range(0, x_ref.shape[0], 128):
        rows = slice(start, start + 128)
        # Each lane now holds one head. Both transposes operate on packed bf16.
        x = x_ref[rows, :].T.astype(jnp.float32)
        ss = x * x
        # Fold whole registers in a tree before reducing the eight sublanes.
        for half in (64, 32, 16, 8):
            ss = ss[:half, :] + ss[half:, :]
        total = jnp.sum(ss, axis=0, keepdims=True)
        scale = jax.lax.rsqrt(total * (1.0 / 128) + EPS)
        normalized = (x * scale).astype(jnp.bfloat16)
        out_ref[rows, :] = normalized.T * weight


def _head_norm(x, weight):
    rows = x.shape[0]
    block_rows = math.gcd(rows, 2048)
    block = pl.BlockSpec((block_rows, 128), lambda i: (i, 0))
    weights = pl.BlockSpec((1, 128), lambda i: (0, 0))
    options = {}
    if jax.default_backend() != "tpu":
        options["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        _head_kernel,
        out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
        grid=(rows // block_rows,),
        in_specs=(block, weights),
        out_specs=block,
        **options,
    )(x, weight[None, :])


def run(x, weight):
    if x.shape[1] == 128 and x.shape[0] % 128 == 0:
        return _head_norm(x, weight)

    xf = x.astype(jnp.float32)
    normed = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return weight * normed.astype(jnp.bfloat16)

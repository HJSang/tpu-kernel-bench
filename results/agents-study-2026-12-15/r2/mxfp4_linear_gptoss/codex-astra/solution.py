"""MXFP4 linear with tiled unpacking into the MXU's K-by-N operand."""

import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _unpack_tile(packed_ref, scales_ref, weights_ref):
    groups, width = scales_ref.shape

    # Split 2**(s - 127) between two normal, exact fp32 factors. This
    # also works at s=0 and s=255 where a single exponent field would
    # encode zero or infinity. The two biased exponents sum to s + 127.
    total = scales_ref[...].astype(jnp.uint32) + 127
    half = total >> 1
    a = lax.bitcast_convert_type(half << 23, jnp.float32)
    b = lax.bitcast_convert_type((total - half) << 23, jnp.float32)

    # A TPU bitcast expands the second-to-last dimension low nibble
    # first. The 32 rows of each group therefore stay in input order.
    codes = pltpu.bitcast(packed_ref[...], jnp.float4_e2m1fn)
    values = codes.astype(jnp.float32).reshape(groups, 32, width)
    scaled = values * a[:, None, :] * b[:, None, :]
    weights_ref[...] = scaled.reshape(groups * 32, width).astype(jnp.bfloat16)


def _weights(w_blocks, w_scales):
    n, groups, _ = w_blocks.shape
    # Keep output channels on the 128 lanes throughout unpacking.
    packed = w_blocks.transpose(1, 2, 0).reshape(groups * 16, n)
    bg, bn = 8, 256

    def spec(rows_per_group):
        return pl.BlockSpec((bg * rows_per_group, bn), lambda i, j: (i, j))

    options = {}
    if jax.default_backend() != "tpu":
        options["interpret"] = pltpu.InterpretParams()

    return pl.pallas_call(
        _unpack_tile,
        out_shape=jax.ShapeDtypeStruct((groups * 32, n), jnp.bfloat16),
        grid=(pl.cdiv(groups, bg), pl.cdiv(n, bn)),
        in_specs=[spec(16), spec(1)],
        out_specs=spec(32),
        **options,
    )(packed, w_scales.T)


def run(x, w_blocks, w_scales, bias):
    w = _weights(w_blocks, w_scales)
    y = jnp.dot(x, w, preferred_element_type=jnp.float32)
    return y.astype(jnp.bfloat16) + bias

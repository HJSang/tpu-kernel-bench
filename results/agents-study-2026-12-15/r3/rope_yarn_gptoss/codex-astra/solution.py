"""Split-half YaRN RoPE for GPT-OSS on TPU7x."""

import math

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import numpy as np


def _frequencies():
    def correction(n):
        return 32 * math.log(4096 / (2 * math.pi * n)) / math.log(150000)

    lo = max(correction(32), 0)
    hi = min(correction(1), 63)
    j = np.arange(32, dtype=np.float32)
    p = np.float32(150000) ** (j / np.float32(32))
    ramp = np.clip((j - np.float32(lo)) / np.float32(hi - lo), 0, 1)
    return jnp.asarray((1 - ramp) / p + ramp / (np.float32(32) * p))


INV_FREQ = _frequencies()
ATTENTION_FACTOR = np.float32(1 + 0.1 * math.log(32))


def _rotate_heads(x, cos, sin, width):
    # TPU7x puts tokens in the minor dimension for long sequences. A pair
    # of whole heads is contiguous, and both heads use the same coefficients.
    tokens, heads, dim = x.shape
    head_spec = pl.BlockSpec((2, dim, tokens), lambda i: (i, 0, 0))
    coeff_spec = pl.BlockSpec((32, tokens), lambda i: (0, 0))

    def kernel(x_ref, cos_ref, sin_ref, out_ref):
        def rotate_tile(i, _):
            cols = pl.ds(i * width, width)
            c = cos_ref[:, cols]
            s = sin_ref[:, cols]
            for h in range(2):
                a = x_ref[h, :32, cols]
                b = x_ref[h, 32:, cols]
                out_ref[h, :32, cols] = a * c - b * s
                out_ref[h, 32:, cols] = b * c + a * s

        jax.lax.fori_loop(0, tokens // width, rotate_tile, None)

    options = {} if jax.default_backend() == "tpu" else dict(interpret=pltpu.InterpretParams())
    rotate = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((heads, dim, tokens), x.dtype),
        grid=(heads // 2,),
        in_specs=[head_spec, coeff_spec, coeff_spec],
        out_specs=head_spec,
        **options,
    )
    return rotate(x.transpose(1, 2, 0), cos, sin).transpose(2, 0, 1)


def _prefill(q, k, positions, width=512):
    phase = positions.astype(jnp.float32)[None, :] * INV_FREQ[:, None]
    cos = (jnp.cos(phase) * ATTENTION_FACTOR).astype(jnp.bfloat16)
    sin = (jnp.sin(phase) * ATTENTION_FACTOR).astype(jnp.bfloat16)
    return _rotate_heads(q, cos, sin, width), _rotate_heads(k, cos, sin, width)


def run(q, k, positions):
    if q.shape[0] == 8192:
        return _prefill(q, k, positions)

    # For short sequences the native layout has channels in the minor
    # dimension, and XLA keeps the split outputs on chip.
    phase = positions.astype(jnp.float32)[:, None] * INV_FREQ[None, :]
    cos = (jnp.cos(phase) * ATTENTION_FACTOR).astype(jnp.bfloat16)[:, None, :]
    sin = (jnp.sin(phase) * ATTENTION_FACTOR).astype(jnp.bfloat16)[:, None, :]

    def rotate(x):
        a, b = x[..., :32], x[..., 32:]
        return jnp.concatenate((a * cos - b * sin, b * cos + a * sin), axis=-1)

    return rotate(q), rotate(k)

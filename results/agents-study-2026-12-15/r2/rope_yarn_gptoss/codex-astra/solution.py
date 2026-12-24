"""Split-half YaRN RoPE for gpt-oss on TPU7x."""

import math

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import numpy as np


def _frequencies():
    def correction(n):
        return 64 * math.log(4096 / (n * 2 * math.pi)) / (2 * math.log(150000))

    j = np.arange(32, dtype=np.float32)
    p = np.float32(150000) ** (j / np.float32(32))
    lo, hi = max(correction(32), 0), min(correction(1), 63)
    ramp = np.clip((j - np.float32(lo)) / np.float32(hi - lo), 0, 1)
    return jnp.asarray((1 - ramp) / p + ramp / (32 * p))


INV_FREQ = _frequencies()
SCALE = np.float32(1 + 0.1 * math.log(32))
HEADS_PER_BLOCK = 2
TOKEN_TILE = 512


def _rotate_kernel(x, cos, sin, out):
    def rotate_tile(i, _):
        span = pl.ds(i * TOKEN_TILE, TOKEN_TILE)
        c, s = cos[:, span], sin[:, span]
        a, b = x[:, :32, span], x[:, 32:, span]
        # Broadcast each coefficient tile over both heads. Write the two
        # halves directly to their final locations in the same output block.
        out[:, :32, span] = a * c - b * s
        out[:, 32:, span] = b * c + a * s

    jax.lax.fori_loop(0, x.shape[-1] // TOKEN_TILE, rotate_tile, None)


def _rotate_prefill(x, cos, sin):
    # TPU7x stores these long inputs with tokens minor. The transpose and
    # its inverse become bitcasts, and a pair of whole heads is contiguous.
    x = x.transpose(1, 2, 0)
    heads, dim, tokens = x.shape
    block = pl.BlockSpec((HEADS_PER_BLOCK, dim, tokens), lambda h: (h, 0, 0))
    options = {}
    if jax.default_backend() != "tpu":
        options["interpret"] = pltpu.InterpretParams()
    y = pl.pallas_call(
        _rotate_kernel,
        grid=(heads // HEADS_PER_BLOCK,),
        in_specs=(block, pl.BlockSpec(), pl.BlockSpec()),
        out_specs=block,
        out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
        **options,
    )(x, cos, sin)
    return y.transpose(2, 0, 1)


def run(q, k, positions):
    pos = positions.astype(jnp.float32)
    if q.shape[0] == 8192:
        phase = INV_FREQ[:, None] * pos[None, :]
        cos = (jnp.cos(phase) * SCALE).astype(jnp.bfloat16)
        sin = (jnp.sin(phase) * SCALE).astype(jnp.bfloat16)
        return _rotate_prefill(q, cos, sin), _rotate_prefill(k, cos, sin)

    # Short sequences use the default token-major layout and fit in VMEM.
    phase = pos[:, None] * INV_FREQ[None, :]
    cos = (jnp.cos(phase) * SCALE).astype(jnp.bfloat16)[:, None, :]
    sin = (jnp.sin(phase) * SCALE).astype(jnp.bfloat16)[:, None, :]

    def rotate(x):
        a, b = x[..., :32], x[..., 32:]
        return jnp.concatenate((a * cos - b * sin, b * cos + a * sin), axis=-1)

    return rotate(q), rotate(k)

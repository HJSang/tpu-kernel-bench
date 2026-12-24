"""Split-half YaRN rotary embeddings for gpt-oss."""
import math

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import numpy as np


def _frequencies():
    j = np.arange(32, dtype=np.float32)
    p = np.float32(150000) ** (j / np.float32(32))

    def correction(n):
        return 32 * math.log(4096 / (n * 2 * math.pi)) / math.log(150000)

    lo, hi = max(correction(32), 0), min(correction(1), 63)
    ramp = np.clip((j - np.float32(lo)) / np.float32(hi - lo), 0, 1)
    return jnp.asarray((1 - ramp) / p + ramp / (32 * p))


INV_FREQ = _frequencies()
ATTENTION_FACTOR = np.float32(1 + 0.1 * math.log(32))


def _rotate_block(x, cos, sin, out):
    # Work on a strip of each head at a time. Both halves use the same
    # bf16 coefficients and go directly to their final output locations.
    width = 2048
    tiles = cos.shape[1] // width

    @pl.loop(0, x.shape[0] * tiles)
    def body(i):
        h = i // tiles
        t = pl.ds((i % tiles) * width, width)
        a, b = x[h, :32, t], x[h, 32:, t]
        c, s = cos[:, t], sin[:, t]
        out[h, :32, t] = a * c - b * s
        out[h, 32:, t] = b * c + a * s


def _prefill(x, cos, sin):
    # Put tokens on TPU lanes, with entire heads contiguous in HBM.
    x = x.transpose(1, 2, 0)
    heads, d, tokens = x.shape
    # Double-buffer 4 MiB at a time for Q. Use smaller blocks for K so
    # there are still enough iterations to pipeline the transfers.
    group = 4 if heads == 64 else 1
    block = pl.BlockSpec((group, d, tokens), lambda h: (h, 0, 0))
    table = pl.BlockSpec((32, tokens), lambda h: (0, 0))
    options = {} if jax.default_backend() == "tpu" else dict(interpret=pltpu.InterpretParams())
    y = pl.pallas_call(
        _rotate_block,
        out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
        grid=(heads // group,),
        in_specs=[block, table, table],
        out_specs=block,
        **options,
    )(x, cos, sin)
    return y.transpose(2, 0, 1)


def run(q, k, positions):
    phase = positions.astype(jnp.float32)[:, None] * INV_FREQ[None, :]
    cos = (jnp.cos(phase) * ATTENTION_FACTOR).astype(jnp.bfloat16)
    sin = (jnp.sin(phase) * ATTENTION_FACTOR).astype(jnp.bfloat16)

    if q.shape[0] == 8192:
        return _prefill(q, cos.T, sin.T), _prefill(k, cos.T, sin.T)

    # On short inputs XLA keeps the split results in on-chip memory.
    def rotate(x):
        a, b = x[..., :32], x[..., 32:]
        c, s = cos[:, None, :], sin[:, None, :]
        return jnp.concatenate((a * c - b * s, b * c + a * s), axis=-1)

    return rotate(q), rotate(k)

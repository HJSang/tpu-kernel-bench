"""Qwen3.5 text RoPE for a single TPU TensorCore."""
import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import numpy as np


def _short_rope(x, positions):
    # Retain the small XLA computation for decode.
    exponent = jnp.arange(0, 64, 2, dtype=jnp.float32) / jnp.float32(64)
    inv_freq = jnp.float32(1) / jnp.float32(10000000) ** exponent
    angles = positions.astype(jnp.float32)[:, None, None] * inv_freq[None, None, :]
    cos = jnp.cos(angles).astype(jnp.bfloat16)
    sin = jnp.sin(angles).astype(jnp.bfloat16)
    a, b = x[..., :32], x[..., 32:64]
    return jnp.concatenate((a * cos - b * sin, b * cos + a * sin, x[..., 64:]), -1)


def _pack_table(x):
    # Each pair of adjacent heads uses the same bf16 coefficient.
    bits = lax.bitcast_convert_type(x.astype(jnp.bfloat16), jnp.uint16)
    word = bits.astype(jnp.int32)
    return word | (word << 16)


def _tables(positions):
    exponent = np.arange(32, dtype=np.float32) / np.float32(32)
    freq = np.float32(1) / np.float32(10000000) ** exponent
    # cos is even. Negating the first half's angles folds the minus into sin.
    signed = np.concatenate((-freq, freq, np.zeros(64, np.float32)))
    angles = positions.astype(jnp.float32)[:, None] * jnp.asarray(signed)[None, :]
    return _pack_table(jnp.cos(angles)), _pack_table(jnp.sin(angles))


def _rotate(x, cos, sin):
    # The TPU packs pairs along the head axis. A lane gather on one word
    # swaps the 32-channel halves for both heads simultaneously.
    words = pltpu.bitcast(x, jnp.int32)
    lane = lax.broadcasted_iota(jnp.int32, words.shape, 1)
    partner = jnp.take_along_axis(
        words, lane ^ 32, axis=1, mode="promise_in_bounds",
        wrap_negative_indices=False,
    )
    c = pltpu.bitcast(jnp.broadcast_to(cos, words.shape), jnp.bfloat16)
    s = pltpu.bitcast(jnp.broadcast_to(sin, words.shape), jnp.bfloat16)
    rotated = x * c + pltpu.bitcast(partner, jnp.bfloat16) * s
    result = lax.select(lane < 64, pltpu.bitcast(rotated, jnp.int32), words)
    return pltpu.bitcast(result, jnp.bfloat16)


def _kernel(q, k, cos, sin, qo, ko):
    def body(i, _):
        c = cos[pl.ds(i, 1), :]
        s = sin[pl.ds(i, 1), :]
        for x, out in ((q, qo), (k, ko)):
            out[i, :, :128] = _rotate(x[i, :, :128], c, s)
            out[i, :, 128:] = x[i, :, 128:]

    lax.fori_loop(0, q.shape[0], body, None, unroll=8)


def _prefill(q, k, positions):
    # Stream 128 tokens per DMA window, with independent work for 8 tokens
    # unrolled inside each iteration of the VMEM loop.
    block = 128
    q_spec = pl.BlockSpec((block, 24, 256), lambda i: (i, 0, 0))
    k_spec = pl.BlockSpec((block, 4, 256), lambda i: (i, 0, 0))
    table_spec = pl.BlockSpec((block, 128), lambda i: (i, 0))
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        _kernel,
        grid=(q.shape[0] // block,),
        in_specs=(q_spec, k_spec, table_spec, table_spec),
        out_specs=(q_spec, k_spec),
        out_shape=(jax.ShapeDtypeStruct(q.shape, q.dtype),
                   jax.ShapeDtypeStruct(k.shape, k.dtype)),
        **kwargs,
    )(q, k, *_tables(positions))


def run(q, k, positions):
    if q.shape[0] == 8192:
        return _prefill(q, k, positions)
    return _short_rope(q, positions), _short_rope(k, positions)

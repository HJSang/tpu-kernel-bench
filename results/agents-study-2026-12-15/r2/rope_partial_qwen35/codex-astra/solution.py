"""Partial Qwen3.5 RoPE on tiled TPU vectors."""

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


_CHUNK = 16


def _tables(positions):
    # Evaluate the position-independent frequencies in float32 at trace time.
    exponent = np.arange(32, dtype=np.float32) / np.float32(32)
    inv_freq = np.float32(1) / (np.float32(10_000_000) ** exponent)

    # Use a full lane vector. Cosine is even, and negating the first set
    # of angles folds the subtraction into the sine table.
    signed = np.concatenate((-inv_freq, inv_freq, np.zeros(64, np.float32)))
    angles = positions.astype(jnp.float32)[:, None] * jnp.asarray(signed)[None, :]
    return jnp.cos(angles).astype(jnp.bfloat16), jnp.sin(angles).astype(jnp.bfloat16)


def _rotate(x_ref, out_ref, rows, cos, sin):
    x = x_ref[rows, :, :128]

    # Each word holds the same channel from two adjacent heads. Permute
    # both heads together by toggling the bit that selects the 32-lane half.
    words = pltpu.bitcast(x, jnp.int32)
    lane = jax.lax.broadcasted_iota(jnp.int32, words.shape, 2)
    swapped = jnp.take_along_axis(words, lane ^ 32, axis=2)
    partner = pltpu.bitcast(swapped, jnp.bfloat16)

    rotated = x * cos + partner * sin
    active = jax.lax.broadcasted_iota(jnp.int32, x.shape, 2) < 64
    out_ref[rows, :, :128] = jnp.where(active, rotated, x)
    out_ref[rows, :, 128:] = x_ref[rows, :, 128:]


def _kernel(q_ref, k_ref, cos_ref, sin_ref, q_out, k_out):
    def step(i, _):
        rows = pl.ds(i * _CHUNK, _CHUNK)
        cos = cos_ref[rows, :][:, None, :]
        sin = sin_ref[rows, :][:, None, :]
        _rotate(q_ref, q_out, rows, cos, sin)
        _rotate(k_ref, k_out, rows, cos, sin)

    jax.lax.fori_loop(0, q_ref.shape[0] // _CHUNK, step, None)


def run(q, k, positions):
    cos, sin = _tables(positions)
    tokens = q.shape[0]
    # Amortize DMA over multiple chunks on prefill. Pallas pads the last
    # block, and no operation mixes tokens.
    block = min(128, pl.cdiv(tokens, _CHUNK) * _CHUNK)
    q_spec = pl.BlockSpec((block, 24, 256), lambda i: (i, 0, 0))
    k_spec = pl.BlockSpec((block, 4, 256), lambda i: (i, 0, 0))
    table_spec = pl.BlockSpec((block, 128), lambda i: (i, 0))
    return pl.pallas_call(
        _kernel,
        out_shape=(jax.ShapeDtypeStruct(q.shape, q.dtype),
                   jax.ShapeDtypeStruct(k.shape, k.dtype)),
        grid=(pl.cdiv(tokens, block),),
        in_specs=(q_spec, k_spec, table_spec, table_spec),
        out_specs=(q_spec, k_spec),
        interpret=False if jax.default_backend() == "tpu" else pltpu.InterpretParams(),
    )(q, k, cos, sin)

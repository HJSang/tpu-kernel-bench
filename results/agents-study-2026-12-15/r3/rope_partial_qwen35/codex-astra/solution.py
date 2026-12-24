"""Partial RoPE on the first 64 channels of Qwen3.5 Q and K."""

import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import numpy as np


def _short(x, positions):
    exponent = jnp.arange(0, 64, 2, dtype=jnp.float32) / jnp.float32(64)
    inv_freq = jnp.float32(1) / jnp.float32(10000000) ** exponent
    angles = positions.astype(jnp.float32)[:, None, None] * inv_freq[None, None, :]
    c = jnp.cos(angles).astype(jnp.bfloat16)
    s = jnp.sin(angles).astype(jnp.bfloat16)
    a, b = x[..., :32], x[..., 32:64]
    return jnp.concatenate((a * c - b * s, b * c + a * s, x[..., 64:]), axis=-1)


def _rotate(x, c, s):
    # Each int32 holds two adjacent heads at the same lane. XOR with 32
    # exchanges the halves of each 64-lane group in a single gather.
    words = pltpu.bitcast(x, jnp.int32)
    lanes = lax.broadcasted_iota(jnp.int32, words.shape, 1)
    paired = jnp.take_along_axis(
        words, lanes ^ 32, axis=1, mode="promise_in_bounds",
        wrap_negative_indices=False,
    )
    rotated = x * c + pltpu.bitcast(paired, jnp.bfloat16) * s
    result = jnp.where(lanes < 64, pltpu.bitcast(rotated, jnp.int32), words)
    return pltpu.bitcast(result, jnp.bfloat16)


def _kernel(q_ref, k_ref, table_ref, qo_ref, ko_ref):
    def body(i, _):
        row = table_ref[pl.ds(i, 1), :]
        c = row.astype(jnp.bfloat16)
        s = pltpu.roll(row, 64, axis=1).astype(jnp.bfloat16)
        for src, dst in ((q_ref, qo_ref), (k_ref, ko_ref)):
            dst[i, :, :128] = _rotate(src[i, :, :128], c, s)
            dst[i, :, 128:] = src[i, :, 128:]

    lax.fori_loop(0, q_ref.shape[0], body, None, unroll=4)


def _prefill(q, k, positions, block):
    # Keep the frequency computation static and match the float32 table.
    exponents = np.arange(32, dtype=np.float32) / np.float32(32)
    freq = np.float32(1) / np.float32(10000000) ** exponents
    angles = positions.astype(jnp.float32)[:, None] * jnp.asarray(freq)[None, :]
    c, s = jnp.cos(angles), jnp.sin(angles)
    # One 128-lane row per token. The kernel reads each row once and
    # broadcasts the two 64-channel coefficient vectors to Q and K.
    table = jnp.concatenate((c, c, -s, s), axis=1)
    qs = pl.BlockSpec((block, 24, 256), lambda i: (i, 0, 0))
    ks = pl.BlockSpec((block, 4, 256), lambda i: (i, 0, 0))
    ts = pl.BlockSpec((block, 128), lambda i: (i, 0))
    return pl.pallas_call(
        _kernel,
        out_shape=(jax.ShapeDtypeStruct(q.shape, q.dtype),
                   jax.ShapeDtypeStruct(k.shape, k.dtype)),
        grid=(q.shape[0] // block,),
        in_specs=(qs, ks, ts),
        out_specs=(qs, ks),
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else False,
    )(q, k, table)


def run(q, k, positions):
    if q.shape[0] % 128:
        return _short(q, positions), _short(k, positions)
    return _prefill(q, k, positions, 128)

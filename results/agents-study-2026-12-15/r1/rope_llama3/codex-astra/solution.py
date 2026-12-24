"""Llama-3.1 RoPE with a single lane rotation per 128-wide head."""

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _signed_frequencies():
    # Only the model frequencies are static. Keep the reciprocal and power
    # separate in float32 for accurate phases at long context lengths.
    exponent = np.arange(64, dtype=np.float32) / 64
    base = np.float32(1) / np.power(np.float32(500000), exponent)
    wavelength = np.float32(2 * np.pi) / base
    smooth = (8192 / wavelength - 1) / 3
    middle = (1 - smooth) * base / 8 + smooth * base
    inv = np.where(wavelength > 8192, base / 8,
                   np.where(wavelength < 2048, base, middle))

    # Cosine is even and sine is odd. Put the sign of rotate_half into
    # the first half of the sine table once for all 40 heads.
    return jnp.asarray(np.concatenate((-inv, inv)), dtype=jnp.float32)


def _rotate_block(q, k, cos, sin, q_out, k_out):
    def rotate_rows(i, _):
        rows = pl.ds(i * 64, 64)
        # Broadcast unpacked rows across heads, then pack for bf16 math.
        c = cos[rows, :].astype(jnp.float32)[:, None, :]
        s = sin[rows, :].astype(jnp.float32)[:, None, :]
        for src, dst in ((q, q_out), (k, k_out)):
            x = src[rows, :, :]
            swapped = pltpu.roll(x, shift=64, axis=2)
            cos_heads = jnp.broadcast_to(c, x.shape).astype(jnp.bfloat16)
            sin_heads = jnp.broadcast_to(s, x.shape).astype(jnp.bfloat16)
            dst[rows, :, :] = x * cos_heads + swapped * sin_heads

    if q.shape[0] == 64:
        rotate_rows(0, None)
    else:
        jax.lax.fori_loop(0, q.shape[0] // 64, rotate_rows, None)


def run(q, k, positions):
    angles = positions.astype(jnp.float32)[:, None] * _signed_frequencies()[None, :]
    cos = jnp.cos(angles).astype(jnp.bfloat16)
    sin = jnp.sin(angles).astype(jnp.bfloat16)

    # Stream 128-token blocks for prefill. A single block covers decode.
    tokens = q.shape[0]
    block = 128 if tokens >= 128 else 64
    q_spec = pl.BlockSpec((block, 32, 128), lambda i: (i, 0, 0))
    k_spec = pl.BlockSpec((block, 8, 128), lambda i: (i, 0, 0))
    table = pl.BlockSpec((block, 128), lambda i: (i, 0))
    return pl.pallas_call(
        _rotate_block,
        grid=(pl.cdiv(tokens, block),),
        in_specs=(q_spec, k_spec, table, table),
        out_specs=(q_spec, k_spec),
        out_shape=(jax.ShapeDtypeStruct(q.shape, q.dtype),
                   jax.ShapeDtypeStruct(k.shape, k.dtype)),
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else False,
    )(q, k, cos, sin)

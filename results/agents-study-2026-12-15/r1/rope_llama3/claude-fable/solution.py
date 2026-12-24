"""Llama-3 RoPE for TPU v7x.

Large token counts (prefill): one single-pass Pallas kernel over token blocks. q stays in packed
bf16 vregs; rotate_half is a 64-lane rotate done on the int32 view of the packed data, and the cos /
signed-sin tables arrive as one int32 row per token whose two 16-bit halves both hold the bf16 value,
so a 32-bit sublane broadcast + bitcast yields a fully broadcast bf16 table without any packing work.
Products and the sum are native bf16 ops (rounded to bf16 each, as the contract states).

Small token counts (decode, odd shapes): the plain XLA formulation, with the frequency table as a
host constant.
"""
import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

THETA = 500000.0
_BLOCK_TOKENS = 256
_MIN_PALLAS_TOKENS = 1024


@functools.lru_cache(maxsize=None)
def _inv_freq_table(dim):
    """float32 scaled inverse frequencies (a constant of the shape only)."""
    f32 = np.float32
    exponent = np.arange(0, dim, 2, dtype=f32) / dim
    inv0 = f32(1.0) / (np.asarray(THETA, f32) ** exponent)
    wavelength = f32(2 * np.pi) / inv0
    scaled_low = np.where(wavelength > 8192.0, inv0 / 8.0, inv0)
    smooth = (8192.0 / wavelength - 1.0) / (4.0 - 1.0)
    smoothed = (1 - smooth) * scaled_low / 8.0 + smooth * scaled_low
    medium = (wavelength >= 2048.0) & (wavelength <= 8192.0)
    return np.where(medium, smoothed, scaled_low).astype(f32)


def _inv_freq(dim):
    return np.array(_inv_freq_table(dim), copy=True)


# ----------------------------------------------------------------------------------------------
# Plain XLA path (small workloads).
# ----------------------------------------------------------------------------------------------
def _rope_xla(q, k, positions):
    freqs = positions.astype(jnp.float32)[:, None] * _inv_freq(q.shape[-1])[None, :]
    angles = jnp.concatenate((freqs, freqs), axis=-1)
    cos = jnp.cos(angles).astype(jnp.bfloat16)[:, None, :]
    sin = jnp.sin(angles).astype(jnp.bfloat16)[:, None, :]

    def rotate(x):
        half = x.shape[-1] // 2
        rotated = jnp.concatenate((-x[..., half:], x[..., :half]), axis=-1)
        return (x * cos + rotated * sin).astype(jnp.bfloat16)

    return rotate(q), rotate(k)


# ----------------------------------------------------------------------------------------------
# Pallas path (prefill).
# ----------------------------------------------------------------------------------------------
def _pair_words(x16):
    """bf16 [T, n] -> uint32 [T, n]: the bf16 bit pattern in both 16-bit halves of each word."""
    bits = lax.bitcast_convert_type(x16, jnp.uint16).astype(jnp.uint32)
    return bits | (bits << 16)


def _tables(positions, dim):
    """int32 [T, 1, dim] tables: cos duplicated over both halves, and (-sin, sin)."""
    t = positions.shape[0]
    freqs = positions.astype(jnp.float32)[:, None] * _inv_freq(dim)[None, :]
    cos = jnp.cos(freqs).astype(jnp.bfloat16)
    sin = jnp.sin(freqs).astype(jnp.bfloat16)
    cw = _pair_words(cos)
    sw = _pair_words(sin)
    nsw = sw ^ jnp.uint32(0x80008000)  # -sin: flip the bf16 sign bit in both halves
    cw = jnp.concatenate((cw, cw), axis=-1)
    sw = jnp.concatenate((nsw, sw), axis=-1)
    cw = lax.bitcast_convert_type(cw, jnp.int32).reshape(t, 1, dim)
    sw = lax.bitcast_convert_type(sw, jnp.int32).reshape(t, 1, dim)
    return cw, sw


def _rope_kernel(q_ref, k_ref, cw_ref, sw_ref, qo_ref, ko_ref):
    bf16 = jnp.bfloat16
    cw = cw_ref[...]  # (tb, 1, dim) int32, one row per token
    sw = sw_ref[...]

    def rotate(x_ref, o_ref):
        tb, heads, dim = x_ref.shape
        half = dim // 2
        # int32 view of the packed bf16 rows: (tb, heads // 2, dim).
        xi = pltpu.bitcast(x_ref[...], jnp.int32)
        x = pltpu.bitcast(xi, bf16)
        # rotate_half without the sign: swap the two lane halves.
        r = pltpu.bitcast(pltpu.roll(xi, half, 2), bf16)
        c = pltpu.bitcast(jnp.broadcast_to(cw, (tb, heads // 2, dim)), bf16)
        s = pltpu.bitcast(jnp.broadcast_to(sw, (tb, heads // 2, dim)), bf16)
        o_ref[...] = x * c + r * s

    rotate(q_ref, qo_ref)
    rotate(k_ref, ko_ref)


def _rope_pallas(q, k, positions, block_tokens):
    t, qh, dim = q.shape
    kh = k.shape[1]
    cw, sw = _tables(positions, dim)
    extra = {}
    if jax.default_backend() != "tpu":
        extra["interpret"] = pltpu.InterpretParams()

    def spec(heads):
        return pl.BlockSpec((block_tokens, heads, dim), lambda i: (i, 0, 0))

    return pl.pallas_call(
        _rope_kernel,
        grid=(t // block_tokens,),
        in_specs=[spec(qh), spec(kh), spec(1), spec(1)],
        out_specs=[spec(qh), spec(kh)],
        out_shape=[
            jax.ShapeDtypeStruct(q.shape, jnp.bfloat16),
            jax.ShapeDtypeStruct(k.shape, jnp.bfloat16),
        ],
        **extra,
    )(q, k, cw, sw)


def _use_pallas(q, k):
    t, qh, dim = q.shape
    kh = k.shape[1]
    return (
        t >= _MIN_PALLAS_TOKENS
        and t % _BLOCK_TOKENS == 0
        and dim == 128
        and qh % 16 == 0
        and kh % 2 == 0
        and q.dtype == jnp.bfloat16
        and k.dtype == jnp.bfloat16
    )


def run(q, k, positions):
    if _use_pallas(q, k):
        q_out, k_out = _rope_pallas(q, k, positions, _BLOCK_TOKENS)
        return q_out, k_out
    return _rope_xla(q, k, positions)

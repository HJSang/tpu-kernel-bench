"""Llama-3 RoPE for TPU v7x.

Large token counts: one fused single-pass Pallas kernel (q and k together). The split-half rotation is
a lane roll by 64 inside each 128-lane row, so `out = x*cos + roll(x, 64)*sin_signed` with
sin_signed = concat(-sin, sin); the tables come from one signed-frequency angle array (cos is even,
sin is odd), so no concatenate is ever materialised.
Small token counts (decode): the baseline's XLA formulation with the frequency table as a host constant.
"""
import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

THETA = 500000.0
_TB = 256          # tokens per grid step of the Pallas kernel
_PALLAS_MIN_TOKENS = 1024


@functools.lru_cache(maxsize=None)
def _inv_freq(dim):
    """Llama-3 scaled inverse frequencies, float32, computed on the host at trace time."""
    exponent = np.arange(0, dim, 2, dtype=np.float32) / dim
    inv0 = np.float32(1.0) / (np.asarray(THETA, np.float32) ** exponent)
    wavelength = np.float32(2 * np.pi) / inv0
    scaled_low = np.where(wavelength > 8192.0, inv0 / 8.0, inv0)
    smooth = (8192.0 / wavelength - 1.0) / (4.0 - 1.0)
    smoothed = (1 - smooth) * scaled_low / 8.0 + smooth * scaled_low
    medium = (wavelength >= 2048.0) & (wavelength <= 8192.0)
    return np.where(medium, smoothed, scaled_low).astype(np.float32)


def _run_xla(q, k, positions):
    # The baseline's formulation, minus work that does not depend on the inputs: the frequency table is
    # a host constant (already duplicated to both halves), so no pow/select chain or angle concat on device.
    inv = _inv_freq(q.shape[-1])
    inv2 = jnp.asarray(np.concatenate((inv, inv)))
    angles = positions.astype(jnp.float32)[:, None] * inv2[None, :]
    cos = jnp.cos(angles).astype(jnp.bfloat16)[:, None, :]
    sin = jnp.sin(angles).astype(jnp.bfloat16)[:, None, :]

    def rotate(x):
        half = x.shape[-1] // 2
        rotated = jnp.concatenate((-x[..., half:], x[..., :half]), axis=-1)
        return (x * cos + rotated * sin).astype(jnp.bfloat16)

    return rotate(q), rotate(k)


def _make_kernel(tb, half):
    def kernel(q_ref, k_ref, c_ref, s_ref, qo_ref, ko_ref):
        for t in range(tb):
            c = c_ref[t]  # (1, 128) f32, broadcast over the heads (sublanes)
            s = s_ref[t]
            x = q_ref[t].astype(jnp.float32)  # (32, 128)
            qo_ref[t] = (x * c + pltpu.roll(x, half, 1) * s).astype(jnp.bfloat16)
            y = k_ref[t].astype(jnp.float32)  # (8, 128)
            ko_ref[t] = (y * c + pltpu.roll(y, half, 1) * s).astype(jnp.bfloat16)

    return kernel


def _run_pallas(q, k, positions, tb):
    tokens, qh, dim = q.shape
    kh = k.shape[1]
    half = dim // 2
    inv = _inv_freq(dim)
    inv_signed = jnp.asarray(np.concatenate((-inv, inv)))  # cos even, sin odd: sin comes out pre-signed
    angles = positions.astype(jnp.float32)[:, None] * inv_signed[None, :]  # [tokens, 128]
    cos = jnp.cos(angles).astype(jnp.bfloat16).astype(jnp.float32)[:, None, :]
    sin = jnp.sin(angles).astype(jnp.bfloat16).astype(jnp.float32)[:, None, :]

    def spec(rows):
        return pl.BlockSpec((tb, rows, dim), lambda i: (i, 0, 0))

    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        _make_kernel(tb, half),
        grid=(tokens // tb,),
        in_specs=[spec(qh), spec(kh), spec(1), spec(1)],
        out_specs=[spec(qh), spec(kh)],
        out_shape=[jax.ShapeDtypeStruct(q.shape, jnp.bfloat16), jax.ShapeDtypeStruct(k.shape, jnp.bfloat16)],
        **kwargs,
    )(q, k, cos, sin)


def run(q, k, positions):
    tokens, qh, dim = q.shape
    kh = k.shape[1]
    if (tokens >= _PALLAS_MIN_TOKENS and tokens % _TB == 0 and dim == 128
            and qh % 8 == 0 and kh % 8 == 0
            and q.dtype == jnp.bfloat16 and k.dtype == jnp.bfloat16):
        q_out, k_out = _run_pallas(q, k, positions, _TB)
        return q_out, k_out
    return _run_xla(q, k, positions)

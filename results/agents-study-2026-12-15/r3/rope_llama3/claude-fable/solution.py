"""Llama-3 RoPE for TPU v7x: XLA path with exact float32 frequency constants and half-width trig.

- The 64 inverse frequencies are float32 NumPy constants built at trace time (the contract's math), so
  the device only does `positions * inv` (bit-exact with the float32 definition, also at 131000).
- Prefill-sized inputs: cos/sin are evaluated once per frequency (tokens x 64, not tokens x 128) and
  the two halves are duplicated by a tiny concatenate. Optimization barriers keep XLA from fusing the
  duplication back into the trig loop or into the big elementwise rotate loops.
- Small inputs (decode): the baseline's graph, where fixed per-op cost dominates.
"""
import jax
import jax.numpy as jnp
import numpy as np

_THETA = 500000.0
_HALF_TRIG_MIN_TOKENS = 1024


def _inverse_frequencies(dim):
    f32 = np.float32
    exponent = np.arange(0, dim, 2, dtype=np.float32) / f32(dim)
    inv0 = f32(1.0) / (np.asarray(_THETA, np.float32) ** exponent)
    wavelength = f32(2 * np.pi) / inv0
    scaled_low = np.where(wavelength > 8192.0, inv0 / 8.0, inv0)
    smooth = (8192.0 / wavelength - 1.0) / 3.0
    smoothed = (1 - smooth) * scaled_low / 8.0 + smooth * scaled_low
    medium = (wavelength >= 2048.0) & (wavelength <= 8192.0)
    return np.where(medium, smoothed, scaled_low).astype(np.float32)


def _rotate(x, cos, sin):
    half = x.shape[-1] // 2
    rotated = jnp.concatenate((-x[..., half:], x[..., :half]), axis=-1)
    return (x * cos + rotated * sin).astype(jnp.bfloat16)


def run(q, k, positions):
    tokens, _, dim = q.shape
    inv = jnp.asarray(_inverse_frequencies(dim))
    freqs = positions.astype(jnp.float32)[:, None] * inv[None, :]
    if tokens >= _HALF_TRIG_MIN_TOKENS:
        cos_h = jnp.cos(freqs).astype(jnp.bfloat16)
        sin_h = jnp.sin(freqs).astype(jnp.bfloat16)
        cos_h, sin_h = jax.lax.optimization_barrier((cos_h, sin_h))
        cos = jnp.concatenate((cos_h, cos_h), axis=-1)[:, None, :]
        sin = jnp.concatenate((sin_h, sin_h), axis=-1)[:, None, :]
        cos, sin = jax.lax.optimization_barrier((cos, sin))
    else:
        angles = jnp.concatenate((freqs, freqs), axis=-1)
        cos = jnp.cos(angles).astype(jnp.bfloat16)[:, None, :]
        sin = jnp.sin(angles).astype(jnp.bfloat16)[:, None, :]
    return _rotate(q, cos, sin), _rotate(k, cos, sin)

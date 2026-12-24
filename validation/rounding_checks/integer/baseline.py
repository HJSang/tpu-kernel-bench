"""Llama-3 RoPE follow-up with explicit bfloat16 rounding on finite task inputs."""
from jax import lax
import jax.numpy as jnp

THETA = 500000.0


def inverse_frequencies(dim):
    exponent = jnp.arange(0, dim, 2, dtype=jnp.float32) / dim
    inv0 = jnp.float32(1.0) / (jnp.asarray(THETA, jnp.float32) ** exponent)
    wavelength = jnp.float32(2 * jnp.pi) / inv0
    scaled_low = jnp.where(wavelength > 8192.0, inv0 / 8.0, inv0)
    smooth = (8192.0 / wavelength - 1.0) / 3.0
    smoothed = (1.0 - smooth) * scaled_low / 8.0 + smooth * scaled_low
    medium = (wavelength >= 2048.0) & (wavelength <= 8192.0)
    return jnp.where(medium, smoothed, scaled_low)


def rounded(x):
    # Keep the top 16 float32 bits and round the discarded half to nearest, ties to even.
    bits = lax.bitcast_convert_type(x, jnp.uint32)
    odd = (bits >> 16) & 1
    rounded_bits = (bits + 0x7FFF + odd) & jnp.uint32(0xFFFF0000)
    return lax.bitcast_convert_type(rounded_bits, jnp.float32)


def run(q, k, positions):
    freqs = positions.astype(jnp.float32)[:, None] * inverse_frequencies(q.shape[-1])[None, :]
    angles = jnp.concatenate((freqs, freqs), axis=-1)
    cos = rounded(jnp.cos(angles))[:, None, :]
    sin = rounded(jnp.sin(angles))[:, None, :]

    def rotate(x):
        x = x.astype(jnp.float32)
        half = x.shape[-1] // 2
        rotated = jnp.concatenate((-x[..., half:], x[..., :half]), axis=-1)
        return (rounded(x * cos) + rounded(rotated * sin)).astype(jnp.bfloat16)

    return rotate(q), rotate(k)

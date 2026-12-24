"""Plain JAX Llama-3 RoPE: float32 tables, bf16 cos/sin and application."""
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


def run(q, k, positions):
    freqs = positions.astype(jnp.float32)[:, None] * inverse_frequencies(q.shape[-1])[None, :]
    angles = jnp.concatenate((freqs, freqs), axis=-1)
    cos = jnp.cos(angles).astype(jnp.bfloat16)[:, None, :]
    sin = jnp.sin(angles).astype(jnp.bfloat16)[:, None, :]

    def rotate(x):
        half = x.shape[-1] // 2
        rotated = jnp.concatenate((-x[..., half:], x[..., :half]), axis=-1)
        return (x * cos + rotated * sin).astype(jnp.bfloat16)

    return rotate(q), rotate(k)

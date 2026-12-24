"""Plain JAX DeepSeek-V3 YaRN RoPE: float32 angles, bf16 cos/sin and interleaved-pair rotation."""
import jax.numpy as jnp

THETA = 10000.0
FACTOR = 40.0
ORIGINAL_CONTEXT = 4096.0


def _correction(rotations):
    return 64.0 * jnp.log(ORIGINAL_CONTEXT / (rotations * 2.0 * jnp.pi)) / (2.0 * jnp.log(THETA))


def _rotate(x, cos, sin):
    a, b = x[..., 0::2], x[..., 1::2]
    return jnp.concatenate([a * cos - b * sin, b * cos + a * sin], axis=-1)


def run(q_pe, k_pe, positions):
    dim = q_pe.shape[-1]
    j = jnp.arange(dim // 2, dtype=jnp.float32)
    pos_freqs = THETA ** (2.0 * j / dim)
    low = jnp.maximum(jnp.floor(_correction(32.0)), 0.0)
    high = jnp.minimum(jnp.ceil(_correction(1.0)), dim - 1.0)
    ramp = jnp.clip((j - low) / (high - low), 0.0, 1.0)
    inv = (1.0 / (FACTOR * pos_freqs)) * ramp + (1.0 / pos_freqs) * (1.0 - ramp)
    angle = positions.astype(jnp.float32)[:, None] * inv[None, :]
    cos, sin = jnp.cos(angle).astype(jnp.bfloat16), jnp.sin(angle).astype(jnp.bfloat16)
    return _rotate(q_pe, cos[:, None, :], sin[:, None, :]), _rotate(k_pe, cos, sin)

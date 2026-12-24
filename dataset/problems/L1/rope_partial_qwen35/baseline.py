"""Plain JAX: float32 text-position angles, bf16 tables and rotary arithmetic."""
import jax.numpy as jnp

THETA = 10000000.0
ROTARY_DIM = 64
F32 = jnp.float32
BF16 = jnp.bfloat16


def rope(x, positions):
    exponent = jnp.arange(0, ROTARY_DIM, 2, dtype=F32) / F32(ROTARY_DIM)
    inv_freq = F32(1.0) / F32(THETA) ** exponent
    angles = positions.astype(F32)[:, None, None] * inv_freq[None, None, :]
    cos, sin = jnp.cos(angles).astype(BF16), jnp.sin(angles).astype(BF16)
    x1, x2 = x[..., :32], x[..., 32:64]
    first = (x1 * cos).astype(BF16) - (x2 * sin).astype(BF16)
    second = (x2 * cos).astype(BF16) + (x1 * sin).astype(BF16)
    return jnp.concatenate([first.astype(BF16), second.astype(BF16), x[..., 64:]], axis=-1)


def run(q, k, positions):
    return rope(q, positions), rope(k, positions)

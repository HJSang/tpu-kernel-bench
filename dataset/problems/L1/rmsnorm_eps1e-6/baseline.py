"""Plain JAX, the HF computation: float32 statistics, bf16 output."""
import jax
import jax.numpy as jnp

EPS = 1e-6


def run(x, weight):
    xf = x.astype(jnp.float32)
    normed = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return weight * normed.astype(jnp.bfloat16)

"""Plain JAX: float32 normalization and zero-centered weight product, one bf16 output cast."""
import jax
import jax.numpy as jnp

EPS = 1e-6


def run(x, weight):
    xf = x.astype(jnp.float32)
    normed = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return (normed * (1.0 + weight.astype(jnp.float32))).astype(jnp.bfloat16)

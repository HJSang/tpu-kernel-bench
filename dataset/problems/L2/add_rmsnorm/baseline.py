"""Plain JAX residual add and LlamaRMSNorm, preserving HF's rounding points."""
import jax
import jax.numpy as jnp

EPS = 1e-5


def run(residual, x, weight):
    h = (residual + x).astype(jnp.bfloat16)
    hf = h.astype(jnp.float32)
    normed = hf * jax.lax.rsqrt(jnp.mean(hf * hf, axis=-1, keepdims=True) + EPS)
    return weight * normed.astype(jnp.bfloat16), h

"""Plain JAX: gather bf16 rows and multiply by HF's bf16-rounded embedding scale."""
import jax.numpy as jnp

SCALE = 73.5


def run(embedding, ids):
    return embedding[ids] * jnp.asarray(SCALE, dtype=jnp.bfloat16)

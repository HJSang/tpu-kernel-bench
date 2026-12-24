"""Plain JAX bf16 GEMM with float32 accumulation."""
import jax.numpy as jnp


def run(x, w):
    return jnp.dot(x, w, preferred_element_type=jnp.float32).astype(jnp.bfloat16)

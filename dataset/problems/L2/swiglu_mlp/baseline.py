"""Plain JAX: three bf16 matmuls with float32 accumulation, HF's rounding points."""
import jax
import jax.numpy as jnp


def mm(a, w):
    return jnp.dot(a, w, preferred_element_type=jnp.float32).astype(jnp.bfloat16)


def run(x, w_gate, w_up, w_down):
    return mm(jax.nn.silu(mm(x, w_gate)) * mm(x, w_up), w_down)

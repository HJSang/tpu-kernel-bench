"""Plain JAX LM head: float32 accumulation, lowest-id argmax, no bf16 logits."""
import jax.numpy as jnp


def run(hidden, lm_head):
    logits = jnp.dot(hidden, lm_head, preferred_element_type=jnp.float32)
    return jnp.argmax(logits, axis=1).astype(jnp.int32), jnp.max(logits, axis=1)

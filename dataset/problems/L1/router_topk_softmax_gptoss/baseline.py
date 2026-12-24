"""Plain JAX gpt-oss router with float32 GEMM accumulation and bf16 rounding."""
import jax
import jax.numpy as jnp


def run(x, w, b):
    logits = (jnp.dot(x, w, preferred_element_type=jnp.float32)
              + b.astype(jnp.float32)).astype(jnp.bfloat16)
    top, ids = jax.lax.top_k(logits, 4)
    weights = jax.nn.softmax(top.astype(jnp.float32), axis=-1).astype(jnp.bfloat16)
    return ids.astype(jnp.int32), weights

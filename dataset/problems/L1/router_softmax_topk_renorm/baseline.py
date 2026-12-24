"""Plain JAX Qwen3-MoE router: float32 softmax, top-8, renormalize, bf16 weights."""
import jax
import jax.numpy as jnp

TOP_K = 8


def run(logits):
    probs = jax.nn.softmax(logits, axis=-1).astype(jnp.float32)
    weights, ids = jax.lax.top_k(probs, TOP_K)  # equal values: lower expert id first
    weights = weights / weights.sum(axis=-1, keepdims=True)
    return ids.astype(jnp.int32), weights.astype(jnp.bfloat16)

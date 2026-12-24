"""The Pallas flash attention that ships with JAX, at its default block sizes (128, untuned upstream)."""
from jax.experimental.pallas.ops.tpu import flash_attention


def run(q, k, v):
    return flash_attention.flash_attention(q, k, v, causal=True, sm_scale=q.shape[-1] ** -0.5)

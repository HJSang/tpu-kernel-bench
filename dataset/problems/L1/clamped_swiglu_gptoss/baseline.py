"""Plain JAX gpt-oss clamped SwiGLU on interleaved gate/up values."""
import jax
import jax.numpy as jnp

ALPHA = 1.702
LIMIT = 7.0


def run(gate_up):
    gate, up = gate_up[..., ::2], gate_up[..., 1::2]
    gate = jnp.minimum(gate, LIMIT)
    up = jnp.clip(up, -LIMIT, LIMIT)
    return ((up + 1) * gate * jax.nn.sigmoid(ALPHA * gate)).astype(jnp.bfloat16)

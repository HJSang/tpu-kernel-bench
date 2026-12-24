"""Plain JAX: gate-first tanh-approximate GELU and bf16 elementwise product."""
import jax
import jax.numpy as jnp


def run(gate_up):
    gate, up = jnp.split(gate_up, 2, axis=-1)
    return jax.nn.gelu(gate.astype(jnp.float32), approximate=True).astype(jnp.bfloat16) * up  # torch: gelu in float32, one rounding

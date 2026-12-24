"""Plain JAX: gate first, SiLU rounded to bf16, then a bf16 product."""
import jax
import jax.numpy as jnp


def run(gate_up):
    gate, up = jnp.split(gate_up, 2, axis=1)
    return jax.nn.silu(gate.astype(jnp.float32)).astype(jnp.bfloat16) * up  # torch: silu in float32, one rounding

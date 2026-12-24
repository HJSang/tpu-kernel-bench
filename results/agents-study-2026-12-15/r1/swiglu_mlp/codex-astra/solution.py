"""SwiGLU with a shape-specific fusion boundary for Llama prefill."""

import jax
import jax.numpy as jnp


def _linear(x, weight):
    return jnp.dot(x, weight, preferred_element_type=jnp.float32).astype(jnp.bfloat16)


def run(x, w_gate, w_up, w_down):
    gate = jax.nn.silu(_linear(x, w_gate))
    if x.shape == (4096, 4096) and w_gate.shape[1] == 14336:
        # Fuse SiLU into the gate projection. Otherwise XLA evaluates it
        # for both output-column tiles of the down projection, and picks
        # a reduction tile of 640 instead of an MXU-aligned 768.
        gate = jax.lax.optimization_barrier(gate)
    return _linear(gate * _linear(x, w_up), w_down)

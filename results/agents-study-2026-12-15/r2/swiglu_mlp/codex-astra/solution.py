"""SwiGLU MLP with a separate fusion choice for Llama prefill."""

import jax
import jax.numpy as jnp


def _linear(x, weight):
    return jnp.dot(x, weight, preferred_element_type=jnp.float32).astype(jnp.bfloat16)


def _llama_prefill(x, w_gate, w_up, w_down):
    gate = _linear(x, w_gate)
    up = _linear(x, w_up)

    # SiLU(g) = (g / 2) * (1 + tanh(g / 2)). Keep the sum in float32
    # for negative gates, then round the activation before multiplying.
    half = gate.astype(jnp.float32) * 0.5
    activated = (half * (1.0 + jnp.tanh(half))).astype(jnp.bfloat16)

    # Keep SiLU with the gate projection. The down projection can then
    # fuse just the product and use a 768-wide contracting tile on TPU7x.
    activated = jax.lax.optimization_barrier(activated)
    return _linear(activated * up, w_down)


def run(x, w_gate, w_up, w_down):
    if x.shape == (4096, 4096) and w_gate.shape[1] == 14336:
        return _llama_prefill(x, w_gate, w_up, w_down)
    return _linear(jax.nn.silu(_linear(x, w_gate)) * _linear(x, w_up), w_down)

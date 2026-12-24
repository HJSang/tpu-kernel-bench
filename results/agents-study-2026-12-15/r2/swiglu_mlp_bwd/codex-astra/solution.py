"""SwiGLU VJP with a shared three-output gate projection epilogue."""

import jax
import jax.numpy as jnp
from jax import lax


def _dot(lhs, rhs):
    return jnp.dot(lhs, rhs, preferred_element_type=jnp.float32)


def run(x, w_gate, w_up, w_down, dy):
    bf16, f32 = jnp.bfloat16, jnp.float32
    g = _dot(x, w_gate).astype(bf16).astype(f32)
    u = _dot(x, w_up).astype(bf16)
    dh = _dot(dy, w_down.T)

    # Leave the gate dot available for fusion with the whole pointwise VJP.
    # The up projection and dh are shared inputs to that fusion.
    dh, u = lax.optimization_barrier((dh, u))
    s = jax.nn.sigmoid(g)
    a = (g * s).astype(bf16).astype(f32)
    h = (a * u.astype(f32)).astype(bf16)
    dg = (dh * u) * (s * (1.0 + g * (1.0 - s)))
    du = dh * a

    # Pack the MXU operands once. Keep XLA from recomputing SiLU inside
    # the separate input-gradient and weight-gradient contractions.
    dg, du, h = lax.optimization_barrier((dg.astype(bf16), du.astype(bf16), h))

    # Keep both long contractions symmetric and add their fp32 results
    # in a single pass that also rounds dx.
    dx_gate, dx_up = lax.optimization_barrier(
        (_dot(dg, w_gate.T), _dot(du, w_up.T))
    )
    dx = (dx_gate + dx_up).astype(bf16)
    return dx, _dot(x.T, dg), _dot(x.T, du), _dot(h.T, dy)

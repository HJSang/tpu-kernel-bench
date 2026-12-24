"""SwiGLU VJP with shared BF16 inputs to the gradient matmuls."""

import jax
from jax import lax
import jax.numpy as jnp


def _mm(lhs, rhs):
    return jnp.dot(lhs, rhs, preferred_element_type=jnp.float32)


def run(x, w_gate, w_up, w_down, dy):
    g = _mm(x, w_gate).astype(jnp.bfloat16).astype(jnp.float32)
    u = _mm(x, w_up).astype(jnp.bfloat16)
    dh = _mm(dy, w_down.T)

    # At 4096 tokens XLA keeps x in VMEM. Favor the gate matmul for
    # the joint gradient epilogue there. Otherwise fuse it into dh.
    if x.shape[0] == 4096:
        dh = lax.optimization_barrier(dh)

    s = jax.nn.sigmoid(g)
    a = (g * s).astype(jnp.bfloat16)
    h = a * u
    dg = (dh * u) * (s * (1.0 + g * (1.0 - s)))
    du = dh * a

    # Round once at MXU input precision. Each gradient feeds two dots,
    # so keep their producers out of the individual dot input fusions.
    dg, du = lax.optimization_barrier(
        (dg.astype(jnp.bfloat16), du.astype(jnp.bfloat16))
    )

    # Keep both long reductions independently tiled, then add in FP32.
    dx_gate, dx_up = lax.optimization_barrier(
        (_mm(dg, w_gate.T), _mm(du, w_up.T))
    )
    dx = (dx_gate + dx_up).astype(jnp.bfloat16)
    return dx, _mm(x.T, dg), _mm(x.T, du), _mm(h.T, dy)

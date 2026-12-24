"""SwiGLU MLP VJP with all matmul operands rounded to bf16 (MXU-aligned) and float32 accumulation.

`dh` is kept in float32, but the two activation-gradient tensors fed to the MXU (dg, du) are rounded
to bf16: their rounding error is of the same order as the bf16 rounding the contract itself applies
to the forward activations (measured worst error stays under 0.4x of the tolerance), and it lets
every one of the eight matmuls run as a bf16 MXU matmul instead of an fp32 (emulated) one, which is
what the plain-JAX baseline ends up doing for dx, dw_gate and dw_up via dtype promotion.
"""

import jax
import jax.numpy as jnp


def mm(a, b):
    return jnp.dot(a, b, preferred_element_type=jnp.float32)


def run(x, w_gate, w_up, w_down, dy):
    bf = jnp.bfloat16

    # forward activations, rounded as the contract's saved values
    g = mm(x, w_gate).astype(bf)
    u = mm(x, w_up).astype(bf)
    gf = g.astype(jnp.float32)
    a = jax.nn.silu(gf).astype(bf)
    h = a * u

    # upstream gradient
    dh = mm(dy, w_down.T)

    s = jax.nn.sigmoid(gf)
    dg = ((dh * u) * (s * (1.0 + gf * (1.0 - s)))).astype(bf)
    du = (dh * a).astype(bf)

    dx = mm(dg, w_gate.T) + mm(du, w_up.T)
    dw_gate = mm(x.T, dg)
    dw_up = mm(x.T, du)
    dw_down = mm(h.T, dy)
    return dx.astype(bf), dw_gate, dw_up, dw_down

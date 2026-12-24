"""Plain JAX SwiGLU VJP: float32 matmul accumulation, bf16 saved activations and dx."""
import jax
import jax.numpy as jnp


def mm(a, b):
    return jnp.dot(a, b, preferred_element_type=jnp.float32)


def run(x, w_gate, w_up, w_down, dy):
    g = mm(x, w_gate).astype(jnp.bfloat16)
    u = mm(x, w_up).astype(jnp.bfloat16)
    a = jax.nn.silu(g.astype(jnp.float32)).astype(jnp.bfloat16)  # torch: silu in float32, one rounding
    h = a * u
    dh = mm(dy, w_down.T)
    gf = g.astype(jnp.float32)
    sigmoid = jax.nn.sigmoid(gf)
    dg = (dh * u) * (sigmoid * (1.0 + gf * (1.0 - sigmoid)))
    du = dh * a
    dx = mm(dg, w_gate.T) + mm(du, w_up.T)
    dw_gate = mm(x.T, dg)
    dw_up = mm(x.T, du)
    dw_down = mm(h.T, dy)
    return dx.astype(jnp.bfloat16), dw_gate, dw_up, dw_down

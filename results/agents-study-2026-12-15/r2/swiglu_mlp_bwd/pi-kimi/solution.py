"""SwiGLU MLP backward with bf16 MXU inputs and float32 accumulation."""
import jax
import jax.numpy as jnp


def mm(a, b):
    return jnp.dot(a, b, preferred_element_type=jnp.float32)


def run(x, w_gate, w_up, w_down, dy):
    g = mm(x, w_gate).astype(jnp.bfloat16)
    u = mm(x, w_up).astype(jnp.bfloat16)
    a = jax.nn.silu(g.astype(jnp.float32)).astype(jnp.bfloat16)
    h = a * u
    dh = mm(dy, w_down.T)
    gf = g.astype(jnp.float32)
    sigmoid = jax.nn.sigmoid(gf)
    dg = ((dh * u.astype(jnp.float32)) *
          (sigmoid * (1.0 + gf * (1.0 - sigmoid)))).astype(jnp.bfloat16)
    du = (dh * a.astype(jnp.float32)).astype(jnp.bfloat16)
    dx = mm(dg, w_gate.T) + mm(du, w_up.T)
    dw_gate = mm(x.T, dg)
    dw_up = mm(x.T, du)
    dw_down = mm(h.T, dy)
    return dx.astype(jnp.bfloat16), dw_gate, dw_up, dw_down

"""Fused SwiGLU MLP backward."""
import jax
import jax.numpy as jnp


def mm(a, b):
    return jnp.dot(a, b, preferred_element_type=jnp.float32)


def run(x, w_gate, w_up, w_down, dy):
    # Pair the gate and up projections and their backward matmuls.  Besides
    # avoiding duplicate weight transposes, this gives the MXU long, regular
    # dot operations rather than pairs of smaller ones.
    w_gu = jnp.concatenate((w_gate, w_up), axis=1)
    gu = mm(x, w_gu).astype(jnp.bfloat16)
    g, u = jnp.split(gu, 2, axis=1)
    a = jax.nn.silu(g.astype(jnp.float32)).astype(jnp.bfloat16)
    h = a * u

    dh = mm(dy, w_down.T)
    gf = g.astype(jnp.float32)
    s = jax.nn.sigmoid(gf)
    dg = (dh * u) * (s * (1.0 + gf * (1.0 - s)))
    du = dh * a
    dgu = jnp.concatenate((dg, du), axis=1).astype(jnp.bfloat16)

    dx = mm(dgu, w_gu.T)
    dw_gu = mm(x.T, dgu)
    dw_gate, dw_up = jnp.split(dw_gu, 2, axis=1)
    dw_down = mm(h.T, dy)
    return dx.astype(jnp.bfloat16), dw_gate, dw_up, dw_down

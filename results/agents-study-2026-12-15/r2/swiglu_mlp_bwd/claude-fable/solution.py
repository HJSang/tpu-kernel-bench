"""SwiGLU MLP VJP for TPU v7x: the baseline's XLA matmul path with every matmul operand kept in bf16.

The eight matmuls are the whole cost and XLA's MXU path is kept for all of them.  What changes is the
HBM traffic around them: `dg` and `du` are rounded to bf16 inside the elementwise pass that produces
them (the MXU consumes bf16 operands anyway), so they are written once at half the size and read at
half the size by the four matmuls that consume them, and no bf16 input (`x.T`, `w_gate.T`, `w_up.T`)
is widened to float32 to match a float32 partner.  All matmuls still accumulate in float32.
"""
import jax
import jax.numpy as jnp

F32 = jnp.float32
BF16 = jnp.bfloat16


def mm(a, b):
    # bf16 x bf16 operands on the MXU, float32 accumulation and float32 result.
    return jnp.dot(a, b, preferred_element_type=F32)


def run(x, w_gate, w_up, w_down, dy):
    # Saved forward activations, rounded to bf16 as HF does.
    g = mm(x, w_gate).astype(BF16)
    u = mm(x, w_up).astype(BF16)
    dh = mm(dy, w_down.T)  # float32, consumed only by the elementwise pass below

    # One elementwise pass over (g, u, dh): a single sigmoid shared by a, h, dg and du.
    gf = g.astype(F32)
    s = jax.nn.sigmoid(gf)
    a = (gf * s).astype(BF16)  # silu in float32, one rounding
    h = a * u
    dg = ((dh * u) * (s * (1.0 + gf * (1.0 - s)))).astype(BF16)
    du = (dh * a).astype(BF16)

    dx = mm(dg, w_gate.T) + mm(du, w_up.T)
    dw_gate = mm(x.T, dg)
    dw_up = mm(x.T, du)
    dw_down = mm(h.T, dy)
    return dx.astype(BF16), dw_gate, dw_up, dw_down

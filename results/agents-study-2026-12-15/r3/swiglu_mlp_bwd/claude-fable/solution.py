"""SwiGLU MLP VJP for TPU v7x: all eight matmuls are bf16 x bf16 MXU passes with float32 accumulation.

The baseline feeds float32 dg/du into four of its matmuls, which promotes the bf16 weights and x to
float32 and streams float32 operands through the MXU path.  Here dg and du are rounded to bf16 once in
the fused elementwise pass, so every matmul reads native bf16 operands (half the HBM traffic, no
weight / activation up-conversions) and still accumulates in float32.
"""
import jax
import jax.numpy as jnp

_BF16 = jnp.bfloat16
_F32 = jnp.float32


def _mm(a, b):
    return jnp.dot(a, b, preferred_element_type=_F32)


def run(x, w_gate, w_up, w_down, dy):
    # Saved (HF-rounded) forward activations.
    g = _mm(x, w_gate).astype(_BF16)
    u = _mm(x, w_up).astype(_BF16)
    gf = g.astype(_F32)
    sig = jax.nn.sigmoid(gf)
    af = gf * sig  # silu in float32, one rounding
    a = af.astype(_BF16)
    h = a * u

    # Backward elementwise part in float32, rounded once to bf16 for the MXU.
    dh = _mm(dy, w_down.T)
    # silu'(g) = s*(1 + g*(1-s)) = s + silu(g)*(1-s): reuses the unrounded float32 silu.
    dg = ((dh * u) * (sig + af * (1.0 - sig))).astype(_BF16)
    du = (dh * a).astype(_BF16)

    dx = (_mm(dg, w_gate.T) + _mm(du, w_up.T)).astype(_BF16)
    dw_gate = _mm(x.T, dg)
    dw_up = _mm(x.T, du)
    dw_down = _mm(h.T, dy)
    return dx, dw_gate, dw_up, dw_down

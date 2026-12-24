"""Gemma 3 GELU-tanh and multiply: XLA-fused, with the tanh replaced by a clamped odd polynomial.

gelu_tanh(x) = x * w(x), w(x) = 0.5 * (1 + tanh(c * (x + 0.044715 x^3))).  w - 0.5 is odd and saturates, so
on |x| <= 3.375 it is fitted by x * P(x^2) (P of degree 4, weighted minimax fit so that the error of
x * w(x) is at most 1.01e-3 for every x, i.e. below half a bf16 ulp of the activation for |act| >= 0.5),
and x is clamped to +-3.375 outside, where the polynomial hits 0 and 1.  That is 14 cheap float32 vector
ops per element instead of the ~30 (with a divide) of the float32 tanh expansion, in the same single fused
elementwise pass over HBM as the baseline: read gate and up once, write out once.

The activation is still computed in float32 and rounded to bf16 once, and the product is a bf16 product,
as in the contract.
"""
import jax.numpy as jnp

_C = 3.375  # clamp point; exact in float32
# 0.5 + x * P(x^2) ~= 0.5 * (1 + tanh(sqrt(2/pi) * (x + 0.044715 x^3))) on [-_C, _C]; _C * P(_C^2) == 0.5
_A0 = 0.39425215125083923
_A1 = -0.059951260685920715
_A2 = 0.006781105883419514
_A3 = -0.00042454557842575014
_A4 = 1.0953182027151342e-05


def _gelu_tanh_f32(x):
    f32 = jnp.float32
    xm = jnp.maximum(x, f32(-_C))  # also the outer factor: below -_C the result is -_C * (~0), never x * ulp
    xc = jnp.minimum(xm, f32(_C))
    s = xc * xc
    p = s * f32(_A4) + f32(_A3)
    p = s * p + f32(_A2)
    p = s * p + f32(_A1)
    p = s * p + f32(_A0)
    return xm * (xc * p + f32(0.5))


def run(gate_up):
    gate, up = jnp.split(gate_up, 2, axis=-1)
    act = _gelu_tanh_f32(gate.astype(jnp.float32)).astype(jnp.bfloat16)  # activation: float32 math, one rounding
    return act * up  # bf16 product

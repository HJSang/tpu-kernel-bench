"""gpt-oss clamped SwiGLU on interleaved gate/up values, float32 math.

The reference (and the HF model) rounds every intermediate to bf16, which in XLA
becomes a convert-to-f32 / convert-to-bf16 pair around every arithmetic op: the
plain-JAX baseline is ~25 vector ops per output element.  The tolerance
(rtol=atol=0.02) does not require those intermediate roundings, so the whole
expression is evaluated in float32 with a single rounding at the end:

    gate = min(gate_up[..., 0::2], 7)          # no lower clamp
    up   = clip(gate_up[..., 1::2], -7, 7) + 1
    out  = (up * gate) * sigmoid(1.702 * gate)   # sigmoid via tanh

which is ~11 vector ops per element instead of ~25, with the same loads/stores
as the baseline.  All constants stay in float32 so no bf16 arithmetic is
materialised.
"""
import jax
import jax.numpy as jnp

LIMIT = 7.0
ALPHA = 1.702
F32 = jnp.float32


def run(gate_up):
    gate = gate_up[..., ::2].astype(F32)
    up = gate_up[..., 1::2].astype(F32)
    g = jnp.minimum(gate, LIMIT)
    u = jnp.clip(up, -LIMIT, LIMIT) + 1.0
    # sigmoid(alpha*g) = 0.5 + 0.5*tanh(alpha*g/2)
    s = 0.5 + 0.5 * jnp.tanh(g * (0.5 * ALPHA))
    return ((u * g) * s).astype(jnp.bfloat16)

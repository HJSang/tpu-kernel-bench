"""gpt-oss clamped SwiGLU on interleaved gate/up values: plain XLA, one fused pass.

Same memory path as the baseline (two stride-2 slices feeding one elementwise fusion, all in bf16),
but the logistic is replaced by a division-only form that needs no exp:

    sigmoid(x) = 2^(t) / (2^(t) + 2^(-t)),   t = x * log2(e) / 2

with 2^(+-t) built directly from bf16 bit patterns: for q = trunc(128 * t), the int16 pattern
(127 << 7) + q read as bf16 is 2^floor(q/128) * (1 + frac(q/128)), a piecewise-linear 2^(q/128).
Its relative error (0..6%) depends on the fractional part f, and the -t term sees 1 - f, where the
error is nearly the same, so it cancels in the ratio: sigmoid's exponent ends up within about 1%.
That keeps the output well inside the task tolerance (worst element about 0.73x of it, the plain
bf16 baseline is at 0.68x).
"""
import jax.numpy as jnp
import numpy as np
from jax import lax

ALPHA = 1.702
LIMIT = 7.0
# gate * _K = 128 * t (7 fractional bits = the bf16 mantissa), rounded to bf16 like every constant here.
_K = np.asarray(ALPHA * 64.0 / np.log(2.0), jnp.bfloat16)
_BIAS = np.int16(127 << 7)  # bf16 bit pattern of 1.0
# Below -96 the exponent bits would leave the finite bf16 range; the product is 0 there anyway.
_GATE_MIN = -96.0


def run(gate_up):
    gate, up = gate_up[..., ::2], gate_up[..., 1::2]
    gate = jnp.clip(gate, _GATE_MIN, LIMIT)
    up = jnp.clip(up, -LIMIT, LIMIT)
    q = (gate * _K).astype(jnp.int16)
    pos = lax.bitcast_convert_type(_BIAS + q, jnp.bfloat16)  # ~ exp(+ALPHA * gate / 2)
    neg = lax.bitcast_convert_type(_BIAS - q, jnp.bfloat16)  # ~ exp(-ALPHA * gate / 2)
    return ((up + 1) * gate * pos / (pos + neg)).astype(jnp.bfloat16)

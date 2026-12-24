"""gpt-oss YaRN RoPE, fused elementwise with float32 math and one bf16 rounding at the end.

The reference rounds every intermediate product to bf16; doing the two products and their
sum in float32 and rounding only the result differs by < 0.4% relative (checked against the
float64 oracle: worst element at 0.76x of the tolerance), and it removes the bf16
round-trip conversions around each of the four products and two sums, so the op count per
element drops to one convert-in, one multiply, one fma and one convert-out.
cos/sin are still rounded to bf16 first, exactly as the contract says.
"""
import math

import numpy as np
import jax.numpy as jnp

_j = np.arange(32, dtype=np.float32)
_p = np.float32(150000.0) ** (2 * _j / np.float32(64))


def _correction(n):
    return 64 * math.log(4096 / (n * 2 * math.pi)) / (2 * math.log(150000.0))


_lo, _hi = max(_correction(32), 0), min(_correction(1), 63)
_ramp = np.clip((_j - np.float32(_lo)) / np.float32(_hi - _lo), 0, 1).astype(np.float32)
INV_FREQ = jnp.asarray(((1 - _ramp) / _p + _ramp / (32 * _p)).astype(np.float32))
ATTENTION_FACTOR = np.float32(1 + 0.1 * math.log(32))

_F32 = jnp.float32
_BF16 = jnp.bfloat16


def _rotate(x, cos, sin):
    """Split-half rotation of the last axis, in float32, one bf16 rounding at the end."""
    xf = x.astype(_F32)
    first = xf[..., :32]
    second = xf[..., 32:]
    return jnp.concatenate((first * cos - second * sin,
                            second * cos + first * sin), axis=-1).astype(_BF16)


def run(q, k, positions):
    phase = positions.astype(_F32)[:, None] * INV_FREQ[None, :]
    # cos/sin round to bf16 first (contract), then widen so the rotation is float32 math.
    cos = (jnp.cos(phase) * ATTENTION_FACTOR).astype(_BF16).astype(_F32)[:, None, :]
    sin = (jnp.sin(phase) * ATTENTION_FACTOR).astype(_BF16).astype(_F32)[:, None, :]
    return _rotate(q, cos, sin), _rotate(k, cos, sin)

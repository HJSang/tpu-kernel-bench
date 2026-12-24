"""gpt-oss YaRN RoPE for TPU v7x.

Small token counts (decode) keep the baseline's XLA program unchanged. Large token counts (prefill)
keep the baseline's bf16 rotation expression, but feed it cos/sin tables that are
  * computed once per (token, frequency) by a float32 sin/cos that shares one range reduction, and
  * already scaled by the attention factor and rounded to bf16,
behind an optimization barrier, so the hot loop over q/k only slices, multiplies and adds.
"""
import math

import jax
import jax.numpy as jnp
import numpy as np

j = np.arange(32, dtype=np.float32)
p = np.float32(150000.0) ** (2 * j / np.float32(64))
correction = lambda n: 64 * math.log(4096 / (n * 2 * math.pi)) / (2 * math.log(150000.0))
lo, hi = max(correction(32), 0), min(correction(1), 63)
ramp = np.clip((j - np.float32(lo)) / np.float32(hi - lo), 0, 1).astype(np.float32)
INV_FREQ_NP = ((1 - ramp) / p + ramp / (32 * p)).astype(np.float32)
ATTENTION_FACTOR = np.float32(1 + 0.1 * math.log(32))

# pi/2 = PIO2_A + PIO2_B + PIO2_C. A and B have 5 significant bits, so k*A and k*B are exact in
# float32 for |k| < 2**19 (phases up to ~8e5 rad; the contract's positions stop at 131000).
PIO2_A = np.float32(1.5625)
PIO2_B = np.float32(17.0 / 2048.0)
PIO2_C = np.float32(math.pi / 2 - 1.5625 - 17.0 / 2048.0)
TWO_OVER_PI = np.float32(2.0 / math.pi)
# Cephes single-precision minimax coefficients on [-pi/4, pi/4].
S1, S2, S3 = np.float32(-1.6666654611e-1), np.float32(8.3321608736e-3), np.float32(-1.9515295891e-4)
C1, C2, C3 = np.float32(4.166664568298827e-2), np.float32(-1.388731625493765e-3), np.float32(2.443315711809948e-5)

SPLIT_TOKENS = 1024  # below this the fixed cost dominates: keep the baseline program


def _rotate(x, cos, sin):
    first, second = x[..., :32], x[..., 32:]
    return jnp.concatenate((first * cos - second * sin,
                            second * cos + first * sin), axis=-1).astype(jnp.bfloat16)


def _tables(positions):
    """(cos, sin) * attention_factor in bf16, [tokens, 32]; float32 phase and trigonometry."""
    phase = positions.astype(jnp.float32)[:, None] * jnp.asarray(INV_FREQ_NP)[None, :]
    kf = jnp.floor(phase * TWO_OVER_PI + np.float32(0.5))
    r = ((phase - kf * PIO2_A) - kf * PIO2_B) - kf * PIO2_C
    z = r * r
    s = r + r * (z * (S1 + z * (S2 + z * S3)))
    c = (np.float32(1.0) - np.float32(0.5) * z) + (z * z) * (C1 + z * (C2 + z * C3))
    quad = kf.astype(jnp.int32)
    odd = (quad & 1) != 0
    pos_af, neg_af = ATTENTION_FACTOR, np.float32(-ATTENTION_FACTOR)
    cos_scale = jnp.where(((quad + 1) & 2) != 0, neg_af, pos_af)   # quadrants 1, 2
    sin_scale = jnp.where((quad & 2) != 0, neg_af, pos_af)         # quadrants 2, 3
    cos = (jnp.where(odd, s, c) * cos_scale).astype(jnp.bfloat16)
    sin = (jnp.where(odd, c, s) * sin_scale).astype(jnp.bfloat16)
    return cos, sin


def run(q, k, positions):
    if q.shape[0] < SPLIT_TOKENS:
        phase = positions.astype(jnp.float32)[:, None] * jnp.asarray(INV_FREQ_NP)[None, :]
        cos = (jnp.cos(phase) * ATTENTION_FACTOR).astype(jnp.bfloat16)[:, None, :]
        sin = (jnp.sin(phase) * ATTENTION_FACTOR).astype(jnp.bfloat16)[:, None, :]
        return _rotate(q, cos, sin), _rotate(k, cos, sin)
    cos, sin = jax.lax.optimization_barrier(_tables(positions))
    cos, sin = cos[:, None, :], sin[:, None, :]
    return _rotate(q, cos, sin), _rotate(k, cos, sin)

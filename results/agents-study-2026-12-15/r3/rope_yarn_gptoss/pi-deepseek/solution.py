"""gpt-oss YaRN RoPE.

The whole op is elementwise, so it is memory bound on the prefill shape; there the plain
JAX (XLA) path is already close to the bandwidth limit and is kept.  On the decode shape
(64 tokens, ~1.2 MB of traffic) the baseline is dominated by the launch cost of several
small kernels (phase, cos, sin, q rotation, k rotation), so a single Pallas TPU kernel
computes the phases, the trigonometry and both rotations in one program.
"""
import math

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

# --- YaRN frequencies, exactly as in the reference (float32 numpy) -------------------
_J = np.arange(32, dtype=np.float32)
_P = np.float32(150000.0) ** (2 * _J / np.float32(64))


def _correction(n):
    return 64 * math.log(4096 / (n * 2 * math.pi)) / (2 * math.log(150000.0))


_LO = max(_correction(32), 0)
_HI = min(_correction(1), 63)
_RAMP = np.clip((_J - np.float32(_LO)) / np.float32(_HI - _LO), 0, 1).astype(np.float32)
INV_FREQ = jnp.asarray((((1 - _RAMP) / _P + _RAMP / (32 * _P))).astype(np.float32))
ATTENTION_FACTOR = np.float32(1 + 0.1 * math.log(32))

# --- float32 sin/cos: Cody-Waite range reduction + Taylor series ---------------------
_TWO_PI = 6.283185307179586476925286766559
_C1 = np.float32(6.28125)  # 8 significant bits: n * C1 is exact in float32
_C2 = np.float32(_TWO_PI - 6.28125)
_INV_TWO_PI = np.float32(1.0 / _TWO_PI)
_SIN_COEFFS = [np.float32(c) for c in (
    1.0 / 6227020800.0, -1.0 / 39916800.0, 1.0 / 362880.0, -1.0 / 5040.0,
    1.0 / 120.0, -1.0 / 6.0, 1.0)]
_COS_COEFFS = [np.float32(c) for c in (
    -1.0 / 87178291200.0, 1.0 / 479001600.0, -1.0 / 3628800.0, 1.0 / 40320.0,
    -1.0 / 720.0, 1.0 / 24.0, -0.5, 1.0)]


def _sin_cos(phase):
    """sin, cos of a float32 tensor, accurate to ~2e-6 for the phases used here."""
    n = (phase * _INV_TWO_PI + np.float32(0.5)).astype(jnp.int32).astype(jnp.float32)
    r = (phase - n * _C1) - n * _C2
    r2 = r * r
    s = jnp.float32(_SIN_COEFFS[0])
    for c in _SIN_COEFFS[1:]:
        s = s * r2 + c
    c_ = jnp.float32(_COS_COEFFS[0])
    for c in _COS_COEFFS[1:]:
        c_ = c_ * r2 + c
    return r * s, c_


def _plain(q, k, positions):
    """Plain JAX path (the baseline); used whenever it is not clearly beaten."""
    phase = positions.astype(jnp.float32)[:, None] * INV_FREQ[None, :]
    cos = (jnp.cos(phase) * ATTENTION_FACTOR).astype(jnp.bfloat16)[:, None, :]
    sin = (jnp.sin(phase) * ATTENTION_FACTOR).astype(jnp.bfloat16)[:, None, :]

    def rotate(x):
        first, second = x[..., :32], x[..., 32:]
        return jnp.concatenate((first * cos - second * sin,
                                second * cos + first * sin), axis=-1).astype(jnp.bfloat16)

    return rotate(q), rotate(k)


def _decode_kernel(q_ref, k_ref, pos_ref, inv_ref, q_out_ref, k_out_ref):
    """One program: phases, sin/cos and both rotations for all 64 tokens."""
    pos = pos_ref[...].astype(jnp.float32)
    sin_, cos_ = _sin_cos(pos[:, None] * inv_ref[...][None, :])
    cos = (cos_ * ATTENTION_FACTOR).astype(jnp.bfloat16)[:, None, :]
    sin = (sin_ * ATTENTION_FACTOR).astype(jnp.bfloat16)[:, None, :]

    def rotate(x):
        first, second = x[:, :, :32], x[:, :, 32:]
        return jnp.concatenate((first * cos - second * sin,
                                second * cos + first * sin), axis=-1)

    qv = q_ref[...]
    kv = k_ref[...]
    q_out_ref[...] = rotate(qv)
    k_out_ref[...] = rotate(kv)


def _decode(q, k, positions):
    out_shape = (jax.ShapeDtypeStruct(q.shape, q.dtype),
                 jax.ShapeDtypeStruct(k.shape, k.dtype))
    if jax.default_backend() != "tpu":
        return pl.pallas_call(
            _decode_kernel, out_shape=out_shape, grid=(1,),
            interpret=pltpu.InterpretParams())(q, k, positions, INV_FREQ)
    return pl.pallas_call(_decode_kernel, out_shape=out_shape, grid=(1,))(
        q, k, positions, INV_FREQ)


def run(q, k, positions):
    if (q.shape == (64, 64, 64) and k.shape == (64, 8, 64)
            and q.dtype == jnp.bfloat16 and k.dtype == jnp.bfloat16):
        return _decode(q, k, positions)
    return _plain(q, k, positions)

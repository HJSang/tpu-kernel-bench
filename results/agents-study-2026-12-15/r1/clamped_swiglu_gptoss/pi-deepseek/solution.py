"""gpt-oss clamped SwiGLU (interleaved gate/up) as a single streaming elementwise pass.

The 5760-wide gate/up vector is interleaved, so the naive `x[..., 0::2]` / `x[..., 1::2]`
split reads HBM with a stride-2 (16-bit-granular) pattern, which is what makes the plain-JAX
baseline slow.  Instead, one 32-bit word of the input holds exactly one (gate, up) pair
(little endian: gate in the low half, up in the high half).  Bitcasting the input to uint32
turns the de-interleave into pure per-lane integer/float ops, so every HBM read and write is
fully contiguous 32-bit/16-bit streaming.

The arithmetic reproduces the reference's bf16 rounding points (sigmoid argument, sigmoid,
gate*sigmoid, up+1, product) so the result matches the float64 oracle essentially bit for bit.
"""

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

ALPHA = 1.702
LIMIT = 7.0
_SH16 = np.uint32(16)
_MASK_HI = np.uint32(0xFFFF0000)

_F32 = jnp.float32


def _rb(x):
    """Round a float32 to bfloat16 precision (as HF does at every step) and back."""
    return x.astype(jnp.bfloat16).astype(jnp.float32)


def run(gate_up):
    rows, width = gate_up.shape
    n = rows * (width // 2)
    # (n, 2) bf16 -> (n,) uint32: word = gate | (up << 16)
    packed = lax.bitcast_convert_type(gate_up.reshape(n, 2), jnp.uint32)
    gate = lax.bitcast_convert_type(packed << _SH16, _F32)
    up = lax.bitcast_convert_type(packed & _MASK_HI, _F32)

    gate = jnp.minimum(gate, _F32(LIMIT))          # no lower clamp
    up = jnp.clip(up, _F32(-LIMIT), _F32(LIMIT))

    a = _rb(gate * _F32(ALPHA))
    sig = _rb(_F32(1.0) / (_F32(1.0) + jnp.exp(-a)))
    glu = _rb(gate * sig)
    up1 = _rb(up + _F32(1.0))
    out = (up1 * glu).astype(jnp.bfloat16)
    return out.reshape(rows, width // 2)

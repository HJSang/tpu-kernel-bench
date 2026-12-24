"""Packed SiLU-and-multiply for TPU v7x.

Large (prefill) shapes: the plain fused XLA loop, which already runs at the HBM copy bandwidth
(478 MB of traffic in 0.172 ms = 2.8 TB/s), so nothing can beat it there.

Small (decode-sized) shapes: the same single fused XLA loop, with the float32 logistic
(full-precision exp, add, divide, multiply) replaced by a short exponential: 2**k from the exponent
bits times a quadratic in the fractional part (relative error 1.7e-3, a tenth of the tolerance),
then one divide. Same slices, same bf16 roundings, about half the vector ops per element.
"""
import jax
import jax.numpy as jnp
from jax import lax

_SMALL_ELEMENTS = 1 << 22  # outputs up to 8 MiB take the short-exponential path

_NEG_LOG2E = -1.4426950408889634
# minimax relative fit of 2**f on [0, 1): max error 1.72e-3
_C0 = 1.001724763209573
_C1 = 0.6576362756565306
_C2 = 0.33718943471476814


def _silu_short(x):
    """x / (1 + exp(-x)) in float32: relative error <= 2e-3, and -0 below -88.7 like float32 logistic."""
    # exp(-x) = 2**t. t <= 128 gives k = 128 -> exponent bits 255 -> +inf -> silu = -0 (x < -88.7);
    # t >= -126 keeps 2**k normal (x > 87.3, where exp(-x) is far below float32 epsilon anyway).
    t = jnp.clip(x * jnp.float32(_NEG_LOG2E), -126.0, 128.0)
    k = jnp.floor(t)
    f = t - k
    p = _C0 + f * (_C1 + f * _C2)
    two_k = lax.bitcast_convert_type(lax.shift_left(k.astype(jnp.int32) + 127, 23), jnp.float32)
    return x / (1.0 + p * two_k)


def run(gate_up):
    gate, up = jnp.split(gate_up, 2, axis=1)
    gate = gate.astype(jnp.float32)
    if gate.size <= _SMALL_ELEMENTS:
        silu = _silu_short(gate)
    else:
        silu = jax.nn.silu(gate)  # exactly the baseline's program: its fused loop is HBM-bound
    return silu.astype(jnp.bfloat16) * up

"""MXFP4 linear (gpt-oss expert weights) for TPU v7x.

Decode-sized calls (few tokens, 128-aligned n): one fused Pallas kernel streams the packed weight bytes
through VMEM, builds the bf16 weights with integer bit operations (no table gather, no f32/bf16 weight
matrix in HBM) and feeds the MXU directly. Nibble de-interleaving is moved to the activations
(x_even @ W_lo^T + x_odd @ W_hi^T), and all lane dimensions are padded to multiples of 128.

Other shapes keep the plain XLA path.
"""
import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

FP4_VALUES = jnp.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], jnp.float32)

_BN = 128            # weight rows (= output lanes) per grid step
_SIGN = -2 ** 31     # int32 sign bit
_M_MASK = 7 << 22    # the 3 magnitude bits of a code, placed at the f32 exponent lsb / mantissa msb
_M_ONE = 1 << 22


def _xla_run(x, w_blocks, w_scales, bias):
    """The baseline's path."""
    n, groups, _ = w_blocks.shape
    lo, hi = FP4_VALUES[w_blocks & 0x0F], FP4_VALUES[w_blocks >> 4]
    vals = jnp.stack([lo, hi], axis=-1).reshape(n, groups, 32)
    w = (vals * jnp.exp2(w_scales.astype(jnp.float32) - 127.0)[..., None]).reshape(n, -1).astype(jnp.bfloat16)
    y = jnp.dot(x, w.T, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
    return y + bias


def _nibble_to_bf16(mm, sg, s1):
    """mm = m << 22 (m = code & 7), sg = sign bit at bit 31, s1 = f32 bits of 2^(scale - 128).

    e2m1 magnitude m >= 2 is (1 + (m & 1) / 2) * 2^((m >> 1) - 1), so value * 2^(scale - 127) has f32 bits
    s1 + (m << 22); m == 1 is 2^(scale - 128) (bits s1) and m == 0 is zero."""
    low = jnp.where(mm == 0, 0, s1)
    bits = jnp.where(mm > _M_ONE, s1 + mm, low) | sg
    return lax.bitcast_convert_type(bits, jnp.float32).astype(jnp.bfloat16)


def _fused_kernel(xe_ref, xo_ref, wb_ref, u_ref, e_ref, bias_ref, out_ref):
    b = wb_ref[...].astype(jnp.int32)                                     # [BN, KP] bytes, 0..255
    # Per-group scale 2^(s - 128), repeated 16x along lanes by the MXU (one nonzero term: exact).
    u = jnp.dot(u_ref[...], e_ref[...], preferred_element_type=jnp.float32)
    s1 = lax.bitcast_convert_type(u, jnp.int32)
    w_lo = _nibble_to_bf16((b << 22) & _M_MASK, (b << 28) & _SIGN, s1)    # even inputs
    w_hi = _nibble_to_bf16((b << 18) & _M_MASK, (b << 24) & _SIGN, s1)    # odd inputs
    dims = (((1,), (1,)), ((), ()))
    acc = lax.dot_general(xe_ref[...], w_lo, dims, preferred_element_type=jnp.float32)
    acc = acc + lax.dot_general(xo_ref[...], w_hi, dims, preferred_element_type=jnp.float32)
    y = acc.astype(jnp.bfloat16).astype(jnp.float32) + bias_ref[...]          # bias block is f32
    out_ref[...] = y.astype(jnp.bfloat16)


def _fused_run(x, w_blocks, w_scales, bias):
    tokens, k = x.shape
    n, groups, _ = w_blocks.shape
    half = k // 2                                   # bytes per weight row
    kp = -(-half // 128) * 128                      # lane-padded
    gp = -(-groups // 128) * 128

    wb = jnp.pad(w_blocks.reshape(n, half), ((0, 0), (0, kp - half)))                  # zero bytes: zero weights
    xe = jnp.pad(x[:, 0::2], ((0, 0), (0, kp - half)))
    xo = jnp.pad(x[:, 1::2], ((0, 0), (0, kp - half)))
    # 2^(scale - 128): a power of two, so the bf16 rounding makes it exact whatever exp2's last bit is.
    u = jnp.exp2(w_scales.astype(jnp.float32) - 128.0).astype(jnp.bfloat16)
    u = jnp.pad(u, ((0, 0), (0, gp - groups)))
    expand = np.zeros((gp, kp), np.float32)
    expand[np.arange(half) // 16, np.arange(half)] = 1.0
    expand = jnp.asarray(expand, jnp.bfloat16)

    interpret = {} if jax.default_backend() == "tpu" else {"interpret": pltpu.InterpretParams()}
    return pl.pallas_call(
        _fused_kernel,
        grid=(n // _BN,),
        in_specs=[
            pl.BlockSpec((tokens, kp), lambda i: (0, 0)),
            pl.BlockSpec((tokens, kp), lambda i: (0, 0)),
            pl.BlockSpec((_BN, kp), lambda i: (i, 0)),
            pl.BlockSpec((_BN, gp), lambda i: (i, 0)),
            pl.BlockSpec((gp, kp), lambda i: (0, 0)),
            pl.BlockSpec((1, _BN), lambda i: (0, i)),
        ],
        out_specs=pl.BlockSpec((tokens, _BN), lambda i: (0, i)),
        out_shape=jax.ShapeDtypeStruct((tokens, n), jnp.bfloat16),
        **interpret,
    )(xe, xo, wb, u, expand, bias.astype(jnp.float32).reshape(1, n))


def run(x, w_blocks, w_scales, bias):
    tokens, k = x.shape
    n, groups, per = w_blocks.shape
    fused = (per == 16 and k == 32 * groups and n % _BN == 0 and tokens % 8 == 0 and tokens <= 256
             and w_blocks.dtype == jnp.uint8 and w_scales.dtype == jnp.uint8)
    if fused:
        return _fused_run(x, w_blocks, w_scales, bias)
    return _xla_run(x, w_blocks, w_scales, bias)

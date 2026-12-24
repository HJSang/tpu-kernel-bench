"""MXFP4 linear (gpt-oss expert weights) for TPU v7x.

Path A (n a multiple of 128, or small n): the weights are dequantized by a Pallas kernel with integer
bit arithmetic straight into bf16 bit patterns, in the [k, n] (in, out) orientation, and XLA's matmul
consumes them. No table gather, no float32 intermediates, no lane interleave: a byte holds the codes
of inputs 2R and 2R+1 of one output, so with inputs along rows both codes are decoded in one int32
lane (two 16-bit fields) and a row bitcast int32 [16, n] -> bf16 [32, n] interleaves them for free.

Path B (everything else, e.g. the square 2880 -> 2880 down projection): the plain XLA formulation.
"""
import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

FP4_VALUES = jnp.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], jnp.float32)

_NIB = np.int32(0x000F000F)    # the two e2m1 codes, one per 16-bit field
_MAG = np.int32(0x00070007)
_ONE = np.int32(0x00010001)
_SIX = np.int32(0x00060006)
_SGN = np.int32(-0x7FFF8000)   # 0x80008000


def _dequant_kernel(bt_ref, base_ref, w_ref, *, groups):
    # bt_ref [16 * groups, bn] uint8: byte R of every output; base_ref [groups, bn] int32:
    # ((scale - 1) << 7) - 64; w_ref [32 * groups, bn] bf16: W^T.
    for p in range(groups // 2):
        # 32 byte rows = two groups = whole uint8 tiles; widened rows stay in order.
        b2 = bt_ref[32 * p:32 * p + 32, :].astype(jnp.int32)           # [32, bn], 0..255
        for h in range(2):
            g = 2 * p + h
            b = b2[16 * h:16 * h + 16, :]
            x = (b | (b << 12)) & _NIB                                 # low code | high code << 16
            mag = x & _MAG
            sign = (x << 12) & _SGN                                    # code bit 3 -> bf16 sign bit
            t = mag + _SIX
            ge2 = (t >> 3) & _ONE                                      # normal e2m1 code (mag >= 2)
            nz = ((t + _ONE) >> 3) & _ONE                              # mag >= 1
            # bf16 bits: mag 0 -> 0; mag 1 -> (s - 1) << 7; mag >= 2 -> ((s - 1) << 7) + (mag << 6)
            bits = nz * base_ref[g:g + 1, :] + ((mag + ge2) << 6)
            w_ref[32 * g:32 * g + 32, :] = pltpu.bitcast(bits | sign, jnp.bfloat16)


def _block_n(n, groups):
    """Output-column block of the dequant kernel, or None for the XLA path."""
    if groups % 2:
        return None
    if n % 128 == 0:
        for bn in (640, 512, 384, 256, 128):
            if n % bn == 0:
                return bn
    if n <= 640:
        return n
    return None


def _dequant_t(w_blocks, w_scales, bn):
    n, groups, _ = w_blocks.shape
    bt = jnp.transpose(w_blocks.reshape(n, groups * 16))                        # [16 * groups, n] uint8
    base = jnp.transpose(((w_scales.astype(jnp.int32) - 1) << 7) - 64)          # [groups, n] int32
    extra = {} if jax.default_backend() == "tpu" else {"interpret": pltpu.InterpretParams()}
    return pl.pallas_call(
        functools.partial(_dequant_kernel, groups=groups),
        grid=(n // bn,),
        in_specs=[pl.BlockSpec((16 * groups, bn), lambda j: (0, j)),
                  pl.BlockSpec((groups, bn), lambda j: (0, j))],
        out_specs=pl.BlockSpec((32 * groups, bn), lambda j: (0, j)),
        out_shape=jax.ShapeDtypeStruct((32 * groups, n), jnp.bfloat16),
        **extra,
    )(bt, base)


def _run_xla(x, w_blocks, w_scales, bias):
    n, groups, _ = w_blocks.shape
    lo, hi = FP4_VALUES[w_blocks & 0x0F], FP4_VALUES[w_blocks >> 4]
    vals = jnp.stack([lo, hi], axis=-1).reshape(n, groups, 32)
    w = (vals * jnp.exp2(w_scales.astype(jnp.float32) - 127.0)[..., None]).reshape(n, -1).astype(jnp.bfloat16)
    y = jnp.dot(x, w.T, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
    return y + bias


def run(x, w_blocks, w_scales, bias):
    n, groups, _ = w_blocks.shape
    bn = _block_n(n, groups)
    if bn is None:
        return _run_xla(x, w_blocks, w_scales, bias)
    wt = _dequant_t(w_blocks, w_scales, bn)                                     # [k, n] bf16
    y = jnp.dot(x, wt, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
    return y + bias

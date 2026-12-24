"""Fused MXFP4 dequantization and linear projection for TPU."""
import math
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


_FP4_VALUES = jnp.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    jnp.float32,
)


def _reference_style(x, w_blocks, w_scales, bias):
    """Small/irregular shapes: retain XLA's well-optimized fallback."""
    n, groups, _ = w_blocks.shape
    lo = _FP4_VALUES[w_blocks & 0x0F]
    hi = _FP4_VALUES[w_blocks >> 4]
    vals = jnp.stack([lo, hi], axis=-1).reshape(n, groups, 32)
    scales = jnp.exp2(w_scales.astype(jnp.float32) - 127.0)
    w = (vals * scales[..., None]).reshape(n, -1).astype(jnp.bfloat16)
    y = jnp.dot(x, w.T, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
    return y + bias


def _dequantize_codes(codes, scales):
    """Form exact bf16 encodings directly, including the MX shared exponent."""
    c = codes.astype(jnp.uint16)
    mag = c & 7
    sign = (c & 8) << 12
    # For nonzero e2m1 values the biased bf16 exponent is
    # (code >> 1) + 126 + (scale - 127).
    exponent = (mag >> 1) + scales - 1
    mantissa = jnp.where(mag == 1, 0, (mag & 1) << 6)
    bits = (exponent << 7) | mantissa | sign
    bits = jnp.where(mag == 0, sign, bits)
    return jax.lax.bitcast_convert_type(bits, jnp.bfloat16)


def _kernel(x_ref, blocks_ref, scales_ref, bias_ref, out_ref):
    blocks = blocks_ref[...]
    scales = scales_ref[...].astype(jnp.uint16)
    lo = _dequantize_codes(blocks & 0x0F, scales[..., None])
    hi = _dequantize_codes(blocks >> 4, scales[..., None])
    n, groups, _ = blocks.shape
    w = jnp.stack([lo, hi], axis=-1).reshape(n, groups * 32)
    acc = jnp.dot(x_ref[...], w.T, preferred_element_type=jnp.float32)
    out_ref[...] = (acc.astype(jnp.bfloat16) + bias_ref[...][:, 0]).astype(jnp.bfloat16)


def _fused(x, w_blocks, w_scales, bias, bm, bn):
    tokens = x.shape[0]
    n, groups, _ = w_blocks.shape

    def x_index(m, q):
        return m, 0

    def w_index(m, q):
        return q, 0, 0

    def s_index(m, q):
        return q, 0

    def b_index(m, q):
        return q, 0

    def o_index(m, q):
        return m, q

    interpret = None if jax.default_backend() == "tpu" else pltpu.InterpretParams()
    return pl.pallas_call(
        _kernel,
        out_shape=jax.ShapeDtypeStruct((tokens, n), jnp.bfloat16),
        grid=(math.ceil(tokens / bm), n // bn),
        in_specs=[
            pl.BlockSpec((bm, x.shape[1]), x_index),
            pl.BlockSpec((bn, groups, 16), w_index),
            pl.BlockSpec((bn, groups), s_index),
            pl.BlockSpec((bn, 1), b_index),
        ],
        out_specs=pl.BlockSpec((bm, bn), o_index),
        interpret=interpret,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel"),
            vmem_limit_bytes=32 * 1024 * 1024,
        ),
    )(x, w_blocks, w_scales, bias[:, None])


def run(x, w_blocks, w_scales, bias):
    tokens, _ = x.shape
    n = w_blocks.shape[0]
    if tokens != 64 or n % 128 != 0:
        return _reference_style(x, w_blocks, w_scales, bias)
    return _fused(x, w_blocks, w_scales, bias, 64, 128)

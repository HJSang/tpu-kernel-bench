"""Gemma3 RMSNorm (1 + weight) as a row-tiled Pallas TPU kernel.

Wide rows (hidden >= 512): per-row float32 sum of squares on the VPU/XLU.
Narrow rows (hidden <= 256, e.g. q/k norm over head_dim 128): the row sum of x^2 is done on the MXU
as x2 @ ones(hidden, hidden), which also broadcasts the sum to every lane. x is bf16, so x^2 has at
most 16 significant bits and splits exactly into hi + lo bf16 parts; both matmuls accumulate in f32,
so the sum matches a float32 reduction (up to f32 summation order).
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6


def _wide_kernel(x_ref, w_ref, o_ref):
    xf = x_ref[...].astype(jnp.float32)
    ms = jnp.mean(xf * xf, axis=-1, keepdims=True)
    inv = jax.lax.rsqrt(ms + EPS)
    w1 = 1.0 + w_ref[...].astype(jnp.float32)
    o_ref[...] = ((xf * inv) * w1).astype(o_ref.dtype)


def _narrow_kernel(x_ref, w_ref, o_ref, *, hidden):
    xf = x_ref[...].astype(jnp.float32)
    x2 = xf * xf
    hi = x2.astype(jnp.bfloat16)
    lo = (x2 - hi.astype(jnp.float32)).astype(jnp.bfloat16)
    ones = jnp.ones((hidden, hidden), jnp.bfloat16)
    s = (jnp.dot(hi, ones, preferred_element_type=jnp.float32)
         + jnp.dot(lo, ones, preferred_element_type=jnp.float32))
    inv = jax.lax.rsqrt(s * (1.0 / hidden) + EPS)
    w1 = 1.0 + w_ref[...].astype(jnp.float32)
    o_ref[...] = ((xf * inv) * w1).astype(o_ref.dtype)


def _pick_block(rows, target):
    if rows <= target:
        return rows
    return max(16, (target // 16) * 16)


def run(x, weight):
    rows, hidden = x.shape
    w2 = weight.reshape(1, hidden)
    interpret = pltpu.InterpretParams() if jax.default_backend() != "tpu" else None

    narrow = hidden <= 256 and hidden % 128 == 0
    if narrow:
        # ~1 MiB bf16 input blocks.
        target = max(16, (1 << 20) // (hidden * 2))
        kernel = functools.partial(_narrow_kernel, hidden=hidden)
    else:
        # ~2.75 MiB bf16 input blocks at hidden 5376 (256 rows); small row counts split into a few
        # steps so input DMA, compute and output DMA overlap.
        target = 256 if hidden >= 2048 else 512
        if rows <= 128 and rows % 64 == 0:
            target = rows // 4
        kernel = _wide_kernel
    br = _pick_block(rows, target)
    grid = (pl.cdiv(rows, br),)

    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((rows, hidden), x.dtype),
        grid=grid,
        in_specs=[pl.BlockSpec((br, hidden), lambda i: (i, 0)),
                  pl.BlockSpec((1, hidden), lambda i: (0, 0))],
        out_specs=pl.BlockSpec((br, hidden), lambda i: (i, 0)),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",),
                                             vmem_limit_bytes=48 * 1024 * 1024),
        interpret=interpret,
    )(x, w2)

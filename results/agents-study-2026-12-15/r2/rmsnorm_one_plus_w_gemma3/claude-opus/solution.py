"""Gemma3 RMSNorm (1 + weight) as Pallas TPU kernels.

- Wide rows (hidden = 5376): row-tiled streaming kernel, lane reduction via jnp.sum.
- Narrow rows (hidden = 128): the per-row sum of squares is done on the MXU as
  (x^2 split into bf16 hi + lo) @ ones(128, 128), which yields the row sum already
  broadcast across all lanes (near-f32 accuracy, no cross-lane XLU reductions).
- Shapes that don't tile cleanly fall back to the plain-JAX path.
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6


def _baseline(x, weight):
    xf = x.astype(jnp.float32)
    normed = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return (normed * (1.0 + weight.astype(jnp.float32))).astype(jnp.bfloat16)


def _wide_kernel(x_ref, w_ref, o_ref, *, inv_h):
    xf = x_ref[...].astype(jnp.float32)
    ss = jnp.sum(xf * xf, axis=-1, keepdims=True)
    inv = jax.lax.rsqrt(ss * inv_h + EPS)
    w1 = 1.0 + w_ref[...].astype(jnp.float32)
    o_ref[...] = ((xf * inv) * w1).astype(o_ref.dtype)


def _narrow_kernel(x_ref, w_ref, o_ref, *, inv_h):
    xf = x_ref[...].astype(jnp.float32)
    sq = xf * xf
    hi = sq.astype(jnp.bfloat16)
    lo = (sq - hi.astype(jnp.float32)).astype(jnp.bfloat16)
    h = x_ref.shape[-1]
    ones = jnp.ones((h, h), jnp.bfloat16)
    ss = jnp.dot(hi, ones, preferred_element_type=jnp.float32)
    ss = ss + jnp.dot(lo, ones, preferred_element_type=jnp.float32)
    inv = jax.lax.rsqrt(ss * inv_h + EPS)
    w1 = 1.0 + w_ref[...].astype(jnp.float32)
    o_ref[...] = ((xf * inv) * w1).astype(o_ref.dtype)


def _call(kernel, x, w2, tm):
    rows, h = x.shape
    kw = {}
    if jax.default_backend() != "tpu":
        kw["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        functools.partial(kernel, inv_h=1.0 / h),
        out_shape=jax.ShapeDtypeStruct((rows, h), jnp.bfloat16),
        grid=(rows // tm,),
        in_specs=[
            pl.BlockSpec((tm, h), lambda i: (i, 0)),
            pl.BlockSpec((1, h), lambda i: (0, 0)),
        ],
        out_specs=pl.BlockSpec((tm, h), lambda i: (i, 0)),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=48 * 1024 * 1024,
        ),
        **kw,
    )(x, w2)


def _pick_tm(rows, target):
    tm = min(target, rows)
    while tm >= 16 and rows % tm:
        tm //= 2
    if tm < 16 or rows % tm:
        return None
    return tm


def run(x, weight):
    rows, h = x.shape
    if h % 128 != 0 or rows % 16 != 0:
        return _baseline(x, weight)
    w2 = weight.reshape(1, h)
    if h == 128:
        tm = _pick_tm(rows, 4096)
        if tm is None:
            return _baseline(x, weight)
        return _call(_narrow_kernel, x, w2, tm)
    # wide rows: ~2.75 MiB bf16 blocks at h=5376
    target = max(16, (256 * 5376) // h // 16 * 16)
    if rows <= 64:
        target = 16
    tm = _pick_tm(rows, target)
    if tm is None:
        return _baseline(x, weight)
    return _call(_wide_kernel, x, w2, tm)

"""Fused single-pass RMSNorm forward + VJP Pallas TPU kernel.

One pass over HBM: reads x, dy (bf16), writes y, dx (bf16); dweight accumulates in a resident
(8, hidden) f32 VMEM scratch across the row-block grid and is reduced to [hidden] on the last step.
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6


def _kernel(x_ref, w_ref, dy_ref, y_ref, dx_ref, dw_ref, acc_ref, *, hidden, rows, bm, masked):
    i = pl.program_id(0)

    @pl.when(i == 0)
    def _():
        acc_ref[...] = jnp.zeros_like(acc_ref)

    xf = x_ref[...].astype(jnp.float32)
    dyf = dy_ref[...].astype(jnp.float32)
    w = w_ref[...]  # (1, hidden) f32
    inv_h = 1.0 / hidden
    ss = jnp.sum(xf * xf, axis=-1, keepdims=True)
    r = jax.lax.rsqrt(ss * inv_h + EPS)
    n = xf * r
    y_ref[...] = (w * n.astype(jnp.bfloat16).astype(jnp.float32)).astype(y_ref.dtype)
    g = dyf * w
    s = jnp.sum(g * xf, axis=-1, keepdims=True)
    coef = (r * r * r) * (s * inv_h)
    dx_ref[...] = (r * g - xf * coef).astype(dx_ref.dtype)

    p = dyf * n
    if masked:
        row = i * bm + jax.lax.broadcasted_iota(jnp.int32, p.shape, 0)
        p = jnp.where(row < rows, p, 0.0)
    if bm % 8 == 0:
        acc_ref[...] += jnp.sum(p.reshape(bm // 8, 8, hidden), axis=0)
    else:
        acc_ref[0:1, :] += jnp.sum(p, axis=0, keepdims=True)

    @pl.when(i == pl.num_programs(0) - 1)
    def _():
        dw_ref[...] = jnp.sum(acc_ref[...], axis=0, keepdims=True)


def run(x, weight, dy):
    rows, hidden = x.shape
    if rows <= 256:
        bm = rows
    else:
        bm = 256
    nb = pl.cdiv(rows, bm)
    masked = rows % bm != 0
    w2 = weight.astype(jnp.float32).reshape(1, hidden)
    kw = {}
    if jax.default_backend() != "tpu":
        kw["interpret"] = pltpu.InterpretParams()
    y, dx, dw = pl.pallas_call(
        functools.partial(_kernel, hidden=hidden, rows=rows, bm=bm, masked=masked),
        grid=(nb,),
        in_specs=[
            pl.BlockSpec((bm, hidden), lambda i: (i, 0)),
            pl.BlockSpec((1, hidden), lambda i: (0, 0)),
            pl.BlockSpec((bm, hidden), lambda i: (i, 0)),
        ],
        out_specs=[
            pl.BlockSpec((bm, hidden), lambda i: (i, 0)),
            pl.BlockSpec((bm, hidden), lambda i: (i, 0)),
            pl.BlockSpec((1, hidden), lambda i: (0, 0)),
        ],
        out_shape=[
            jax.ShapeDtypeStruct((rows, hidden), jnp.bfloat16),
            jax.ShapeDtypeStruct((rows, hidden), jnp.bfloat16),
            jax.ShapeDtypeStruct((1, hidden), jnp.float32),
        ],
        scratch_shapes=[pltpu.VMEM((8, hidden), jnp.float32)],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",), vmem_limit_bytes=48 * 1024 * 1024),
        cost_estimate=pl.CostEstimate(
            flops=12 * rows * hidden, transcendentals=rows,
            bytes_accessed=8 * rows * hidden + 6 * hidden),
        **kw,
    )(x, w2, dy)
    return y, dx, dw.reshape(hidden)

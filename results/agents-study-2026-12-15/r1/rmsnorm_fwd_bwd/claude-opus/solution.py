"""Fused single-pass Pallas TPU RMSNorm forward + VJP.

One HBM pass: read x, dy; write y, dx; accumulate dweight partials in a
resident (8, hidden) float32 output block, summed to (hidden,) outside.
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6


def _kernel(x_ref, w_ref, dy_ref, y_ref, dx_ref, dw_ref, *, ch, nch, hidden):
    @pl.when(pl.program_id(0) == 0)
    def _():
        dw_ref[...] = jnp.zeros_like(dw_ref)

    wf = w_ref[...].astype(jnp.float32)          # (1, H)
    wb = w_ref[...]                              # (1, H) bf16
    inv_h = 1.0 / hidden

    def chunk(i, acc):
        r0 = i * ch
        if not isinstance(r0, int):
            r0 = pl.multiple_of(r0, ch)
        xf = x_ref[pl.ds(r0, ch), :].astype(jnp.float32)
        dyf = dy_ref[pl.ds(r0, ch), :].astype(jnp.float32)
        r = jax.lax.rsqrt(jnp.sum(xf * xf, axis=-1, keepdims=True) * inv_h + EPS)
        n = xf * r
        y_ref[pl.ds(r0, ch), :] = (n.astype(jnp.bfloat16).astype(jnp.float32) * wf).astype(y_ref.dtype)
        g = dyf * wf
        s = jnp.sum(g * xf, axis=-1, keepdims=True)
        k = (r * r) * (s * inv_h)
        dx_ref[pl.ds(r0, ch), :] = (r * (g - xf * k)).astype(dx_ref.dtype)
        p = dyf * n
        if ch % 8 == 0:
            return acc + p.reshape(ch // 8, 8, hidden).sum(axis=0)
        return acc + jnp.concatenate(
            [p.sum(axis=0, keepdims=True), jnp.zeros((7, hidden), jnp.float32)], axis=0)

    acc0 = jnp.zeros((8, hidden), jnp.float32)
    if nch == 1:
        acc = chunk(0, acc0)
    else:
        acc = jax.lax.fori_loop(0, nch, chunk, acc0, unroll=2)
    dw_ref[...] += acc


def _pick(rows):
    for tb in (512, 256, 128, 64, 32, 16):
        if rows % tb == 0:
            return tb, 16
    return rows, rows


def run(x, weight, dy):
    rows, hidden = x.shape
    tb, ch = _pick(rows)
    grid = rows // tb
    interp = {} if jax.default_backend() == "tpu" else {"interpret": pltpu.InterpretParams()}
    kern = functools.partial(_kernel, ch=ch, nch=tb // ch, hidden=hidden)
    row_spec = pl.BlockSpec((tb, hidden), lambda i: (i, 0))
    y, dx, dw = pl.pallas_call(
        kern,
        grid=(grid,),
        in_specs=[row_spec, pl.BlockSpec((1, hidden), lambda i: (0, 0)), row_spec],
        out_specs=[row_spec, row_spec, pl.BlockSpec((8, hidden), lambda i: (0, 0))],
        out_shape=[
            jax.ShapeDtypeStruct((rows, hidden), jnp.bfloat16),
            jax.ShapeDtypeStruct((rows, hidden), jnp.bfloat16),
            jax.ShapeDtypeStruct((8, hidden), jnp.float32),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",), vmem_limit_bytes=48 * 1024 * 1024),
        cost_estimate=pl.CostEstimate(
            flops=20 * rows * hidden, transcendentals=rows,
            bytes_accessed=8 * rows * hidden + 2 * hidden + 32 * hidden),
        **interp,
    )(x, weight.reshape(1, hidden), dy)
    return y, dx, dw.sum(axis=0)

"""Fused single-pass RMSNorm forward + VJP Pallas kernel for TPU.

One pass over HBM: read x, dy once; write y, dx once; dweight accumulated in a VMEM scratch
across the (sequential) row grid and written at the last step.
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6
CH = 16  # rows per inner chunk (one packed bf16 sublane tile)


def _chunk(x_ref, dy_ref, y_ref, dx_ref, acc_ref, w, start, size, inv_h):
    xf = x_ref[pl.ds(start, size), :].astype(jnp.float32)
    dyf = dy_ref[pl.ds(start, size), :].astype(jnp.float32)
    r = jax.lax.rsqrt(jnp.sum(xf * xf, axis=-1, keepdims=True) * inv_h + EPS)
    n = xf * r
    y_ref[pl.ds(start, size), :] = (
        n.astype(jnp.bfloat16).astype(jnp.float32) * w).astype(jnp.bfloat16)
    g = dyf * w
    s = jnp.sum(g * xf, axis=-1, keepdims=True)
    c = r * r * s * inv_h
    dx_ref[pl.ds(start, size), :] = (r * (g - xf * c)).astype(jnp.bfloat16)
    p = dyf * n
    if size % 8 == 0:
        part = p.reshape(size // 8, 8, p.shape[-1]).sum(axis=0)
        acc_ref[...] += part
    else:
        acc_ref[0:1, :] += jnp.sum(p, axis=0, keepdims=True)


def _kernel(x_ref, w_ref, dy_ref, y_ref, dx_ref, dw_ref, acc_ref, *, tm, hidden):
    i = pl.program_id(0)

    @pl.when(i == 0)
    def _():
        acc_ref[...] = jnp.zeros_like(acc_ref)

    w = w_ref[...].astype(jnp.float32)  # (1, hidden)
    inv_h = 1.0 / hidden
    if tm % CH == 0 and tm > CH:
        def body(j, carry):
            start = pl.multiple_of(j * CH, CH)
            _chunk(x_ref, dy_ref, y_ref, dx_ref, acc_ref, w, start, CH, inv_h)
            return carry

        jax.lax.fori_loop(0, tm // CH, body, 0, unroll=2)
    else:
        _chunk(x_ref, dy_ref, y_ref, dx_ref, acc_ref, w, 0, tm, inv_h)

    @pl.when(i == pl.num_programs(0) - 1)
    def _():
        dw_ref[...] = jnp.sum(acc_ref[...], axis=0, keepdims=True)


def run(x, weight, dy):
    rows, hidden = x.shape
    tm_target = 512
    pad = 0
    if rows % tm_target == 0:
        tm = tm_target
    elif rows <= 256:
        tm = rows
    else:
        tm = tm_target
        pad = (-rows) % tm
        x = jnp.pad(x, ((0, pad), (0, 0)))
        dy = jnp.pad(dy, ((0, pad), (0, 0)))
    prows = rows + pad
    grid = (prows // tm,)

    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()

    row_spec = pl.BlockSpec((tm, hidden), lambda i: (i, 0))
    w_spec = pl.BlockSpec((1, hidden), lambda i: (0, 0))
    y, dx, dw = pl.pallas_call(
        functools.partial(_kernel, tm=tm, hidden=hidden),
        grid=grid,
        in_specs=[row_spec, w_spec, row_spec],
        out_specs=[row_spec, row_spec, w_spec],
        out_shape=[
            jax.ShapeDtypeStruct((prows, hidden), jnp.bfloat16),
            jax.ShapeDtypeStruct((prows, hidden), jnp.bfloat16),
            jax.ShapeDtypeStruct((1, hidden), jnp.float32),
        ],
        scratch_shapes=[pltpu.VMEM((8, hidden), jnp.float32)],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=48 * 1024 * 1024,
        ),
        **kwargs,
    )(x, weight.reshape(1, hidden), dy)
    if pad:
        y, dx = y[:rows], dx[:rows]
    return y, dx, dw.reshape(hidden)

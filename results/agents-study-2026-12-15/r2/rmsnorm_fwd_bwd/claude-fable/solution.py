"""RMSNorm forward + VJP for TPU v7x: one fused Pallas pass over the rows.

The XLA baseline streams x and dy from HBM three times (row statistics, the two
elementwise outputs, the column reduction for dweight).  Here every row block is
brought into VMEM once and y, dx and the dweight partial sums are all produced
from that single copy, so HBM traffic is read(x, dy) + write(y, dx) only.
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6
_CHUNK = 16  # rows per inner step: one (16, 128) bf16 tile row == two f32 vreg rows
_LANES = 128
_BLOCKS = (512, 256, 128, 64, 32, 16)  # rows per grid step (DMA block), first that divides


def _reference_path(x, weight, dy):
    """Plain JAX (the baseline's math) for shapes the kernel does not tile."""
    xf = x.astype(jnp.float32)
    rstd = jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    normed = xf * rstd
    y = weight * normed.astype(jnp.bfloat16)
    g = dy.astype(jnp.float32) * weight
    dx = rstd * g - xf * (rstd ** 3 / x.shape[-1]) * jnp.sum(g * xf, axis=-1, keepdims=True)
    dweight = jnp.sum(dy.astype(jnp.float32) * normed, axis=0)
    return y, dx.astype(jnp.bfloat16), dweight


def _kernel(x_ref, dy_ref, w_ref, y_ref, dx_ref, dw_ref, *, block_rows, hidden):
    inv_h = 1.0 / hidden
    tiles = [pl.ds(k * _LANES, _LANES) for k in range(hidden // _LANES)]

    @pl.when(pl.program_id(0) == 0)
    def _init():
        dw_ref[...] = jnp.zeros_like(dw_ref)

    def body(i, carry):
        rows = pl.ds(pl.multiple_of(i * _CHUNK, _CHUNK), _CHUNK)

        # Pass A over the chunk's lane tiles (already in VMEM): row statistics.
        # Everything is written one [16, 128] tile at a time so that the live set
        # stays a handful of vector registers instead of whole [16, hidden] arrays.
        ss = None  # per-row partial sums of x^2, one per lane: [16, 128]
        sg = None  # per-row partial sums of dy*w*x
        for cols in tiles:
            x = x_ref[rows, cols].astype(jnp.float32)
            g = dy_ref[rows, cols].astype(jnp.float32) * w_ref[:, cols]
            xx = x * x
            gx = g * x
            ss = xx if ss is None else ss + xx
            sg = gx if sg is None else sg + gx
        ss = jnp.sum(ss, axis=1, keepdims=True)  # [16, 1]
        sg = jnp.sum(sg, axis=1, keepdims=True)
        r = jax.lax.rsqrt(ss * inv_h + EPS)
        c = (r * r) * (sg * inv_h)
        r = jnp.broadcast_to(r, (_CHUNK, _LANES))
        c = jnp.broadcast_to(c, (_CHUNK, _LANES))

        # Pass B: outputs, tile by tile.
        for cols in tiles:
            x = x_ref[rows, cols].astype(jnp.float32)
            dy = dy_ref[rows, cols].astype(jnp.float32)
            w = w_ref[:, cols]
            n = x * r
            # HF rounding points: bf16(weight * bf16(n)); the bf16*bf16 product is exact in f32.
            y_ref[rows, cols] = (n.astype(jnp.bfloat16).astype(jnp.float32) * w).astype(jnp.bfloat16)
            # dx = r*g - x*r^3*sum(g*x)/hidden = r*(g - x*c), with c = r^2*sum(g*x)/hidden
            dx_ref[rows, cols] = ((dy * w - x * c) * r).astype(jnp.bfloat16)
            dw_ref[:, cols] += dy * n
        return carry

    jax.lax.fori_loop(0, block_rows // _CHUNK, body, 0)


def run(x, weight, dy):
    rows, hidden = x.shape
    block_rows = next((b for b in _BLOCKS if rows % b == 0), None)
    if block_rows is None or hidden % _LANES != 0:
        return _reference_path(x, weight, dy)

    w_rows = jnp.broadcast_to(weight.astype(jnp.float32)[None, :], (_CHUNK, hidden))
    row_spec = pl.BlockSpec((block_rows, hidden), lambda i: (i, 0))
    fixed_spec = pl.BlockSpec((_CHUNK, hidden), lambda i: (0, 0))
    extra = {} if jax.default_backend() == "tpu" else {"interpret": pltpu.InterpretParams()}
    y, dx, dw = pl.pallas_call(
        functools.partial(_kernel, block_rows=block_rows, hidden=hidden),
        grid=(rows // block_rows,),
        in_specs=[row_spec, row_spec, fixed_spec],
        out_specs=[row_spec, row_spec, fixed_spec],
        out_shape=[
            jax.ShapeDtypeStruct((rows, hidden), jnp.bfloat16),
            jax.ShapeDtypeStruct((rows, hidden), jnp.bfloat16),
            jax.ShapeDtypeStruct((_CHUNK, hidden), jnp.float32),
        ],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",)),
        **extra,
    )(x, dy, w_rows)
    return y, dx, jnp.sum(dw, axis=0)

"""RMSNorm (HF LlamaRMSNorm, eps 1e-5) as a row-tiled Pallas TPU kernel."""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-5


def _kernel(x_ref, w_ref, o_ref, *, inv_h):
    xf = x_ref[...].astype(jnp.float32)
    ms = jnp.sum(xf * xf, axis=-1, keepdims=True) * inv_h
    normed = (xf * jax.lax.rsqrt(ms + EPS)).astype(jnp.bfloat16)
    # bf16 x bf16 product is exact in f32, so a bf16 multiply rounds once, like the reference.
    o_ref[...] = (normed * w_ref[...]).astype(o_ref.dtype)


def _baseline(x, weight):
    xf = x.astype(jnp.float32)
    normed = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return weight * normed.astype(jnp.bfloat16)


def _pick_tm(rows, hidden, itemsize):
    target = 2 * 1024 * 1024  # bytes per input block
    row_bytes = hidden * itemsize
    if rows * row_bytes <= target:
        return rows  # single block equal to full array dims
    best = None
    tm = 8
    while tm <= rows and tm * row_bytes <= target:
        if rows % tm == 0:
            best = tm
        tm += 8
    return best


def run(x, weight):
    rows, hidden = x.shape
    tm = _pick_tm(rows, hidden, x.dtype.itemsize)
    if tm is None:
        return _baseline(x, weight)
    w2 = weight.reshape(1, hidden)
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        functools.partial(_kernel, inv_h=1.0 / hidden),
        out_shape=jax.ShapeDtypeStruct((rows, hidden), x.dtype),
        grid=(rows // tm,),
        in_specs=[
            pl.BlockSpec((tm, hidden), lambda i: (i, 0)),
            pl.BlockSpec((1, hidden), lambda i: (0, 0)),
        ],
        out_specs=pl.BlockSpec((tm, hidden), lambda i: (i, 0)),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=48 * 1024 * 1024,
        ),
        cost_estimate=pl.CostEstimate(
            flops=4 * rows * hidden,
            transcendentals=rows,
            bytes_accessed=2 * rows * hidden * x.dtype.itemsize + hidden * weight.dtype.itemsize,
        ),
        **kwargs,
    )(x, w2)

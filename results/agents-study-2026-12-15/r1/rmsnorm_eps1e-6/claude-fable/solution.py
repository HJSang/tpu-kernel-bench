"""RMSNorm (eps 1e-6): out = weight * bf16(x * rsqrt(mean(x^2, -1) + eps)), float32 statistics.

hidden == 128 (the per-head q/k norm): a one-pass Pallas kernel. XLA runs this as two passes over x with a
[rows, 1] float32 intermediate between them; the kernel reads each block of x from HBM once, reduces along
the 128 lanes in place (the row statistic stays in its sublane, so no sublane<->lane shuffles), and writes
the output block. Everything else keeps the baseline's XLA path unchanged.
"""
import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6

_LANES = 128        # the hidden size the kernel handles: one vector register wide
_SUB = 64           # rows per straight-line group: 4 packed bf16 registers -> 8 float32 registers
_SUBS_PER_ITER = 2  # groups per loop iteration
_ITER_ROWS = _SUB * _SUBS_PER_ITER
_BLOCK_ROWS = 8192  # rows per pipeline block: 2 MiB of bf16 in, 2 MiB out (8 MiB double-buffered)


def _xla(x, weight):
    xf = x.astype(jnp.float32)
    normed = xf * lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return weight * normed.astype(jnp.bfloat16)


def _kernel(x_ref, w_ref, o_ref, *, n_iter):
    # bf16 * bf16 is exact in float32, so the float32 product rounded to bf16 is the bf16 product.
    w = jnp.broadcast_to(w_ref[...].astype(jnp.float32), (_SUB, _LANES))

    def body(i, carry):
        for k in range(_SUBS_PER_ITER):
            start = pl.multiple_of(i * _ITER_ROWS + k * _SUB, _SUB)
            xf = x_ref[pl.ds(start, _SUB), :].astype(jnp.float32)
            ss = jnp.sum(xf * xf, axis=-1, keepdims=True)
            r = lax.rsqrt(ss * (1.0 / _LANES) + EPS)
            normed = (xf * r).astype(jnp.bfloat16)  # HF rounds the normalized row to bf16 first
            o_ref[pl.ds(start, _SUB), :] = (normed.astype(jnp.float32) * w).astype(jnp.bfloat16)
        return carry

    lax.fori_loop(0, n_iter, body, 0)


def _rows128(x, weight):
    rows = x.shape[0]
    block = min(rows, _BLOCK_ROWS)
    interpret = {} if jax.default_backend() == "tpu" else {"interpret": pltpu.InterpretParams()}
    return pl.pallas_call(
        functools.partial(_kernel, n_iter=block // _ITER_ROWS),
        out_shape=jax.ShapeDtypeStruct(x.shape, jnp.bfloat16),
        grid=(rows // block,),
        in_specs=[pl.BlockSpec((block, _LANES), lambda i: (i, 0)),
                  pl.BlockSpec((1, _LANES), lambda i: (0, 0))],
        out_specs=pl.BlockSpec((block, _LANES), lambda i: (i, 0)),
        **interpret,
    )(x, weight.reshape(1, _LANES))


def run(x, weight):
    rows, hidden = x.shape
    if (x.dtype == jnp.bfloat16 and weight.dtype == jnp.bfloat16 and hidden == _LANES
            and rows % _ITER_ROWS == 0 and rows % min(rows, _BLOCK_ROWS) == 0):
        return _rows128(x, weight)
    return _xla(x, weight)

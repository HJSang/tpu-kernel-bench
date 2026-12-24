"""Qwen3.5 RMSNorm with (1 + weight): one-pass Pallas kernel for large row counts.

XLA runs this as two HBM passes over x (a reduce, then the scaled map) plus the output write. The
kernel below brings each block of rows into VMEM once, takes the row sums of squares and writes the
scaled rows from that same VMEM copy, so x is read from HBM once instead of twice.

Small or oddly shaped inputs keep the plain XLA formulation (identical to the baseline).
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6

_LANES = 128        # lanes per vector register
_CHUNK = 16         # rows per bf16 vector register (two f32 registers)
_BLOCK_ROWS = 256   # rows per grid step: 2.5 MiB of bf16 per buffer
_MIN_ROWS = 1024    # below this the XLA path is kept
_NACC = 4           # independent accumulator chains per row chunk


def _xla(x, weight):
    xf = x.astype(jnp.float32)
    normed = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return (normed * (1.0 + weight.astype(jnp.float32))).astype(jnp.bfloat16)


def _kernel(x_ref, w_ref, o_ref, *, block_rows, cols):
    ncol = cols // _LANES
    inv_n = 1.0 / cols
    for r in range(0, block_rows, _CHUNK):
        rows = slice(r, r + _CHUNK)
        # Pass 1 (VMEM only): row sums of squares, one bf16 register at a time.
        acc = [None] * _NACC
        for j in range(ncol):
            xf = x_ref[rows, j * _LANES:(j + 1) * _LANES].astype(jnp.float32)
            sq = xf * xf
            k = j % _NACC
            acc[k] = sq if acc[k] is None else acc[k] + sq
        parts = [a for a in acc if a is not None]
        while len(parts) > 1:
            parts = [parts[i] + parts[i + 1] if i + 1 < len(parts) else parts[i]
                     for i in range(0, len(parts), 2)]
        ssum = jnp.sum(parts[0], axis=1, keepdims=True)          # (16, 1)
        scale = jax.lax.rsqrt(ssum * inv_n + EPS)                # (16, 1)
        scale = jnp.broadcast_to(scale, (_CHUNK, _LANES))        # broadcast across lanes once
        # Pass 2 (VMEM only): scale, apply (1 + w), cast once, store.
        for j in range(ncol):
            cs = slice(j * _LANES, (j + 1) * _LANES)
            xf = x_ref[rows, cs].astype(jnp.float32)
            y = (xf * scale) * w_ref[:, cs]
            o_ref[rows, cs] = y.astype(jnp.bfloat16)


def _pallas(x, weight, block_rows=_BLOCK_ROWS):
    rows, cols = x.shape
    w1 = (1.0 + weight.astype(jnp.float32)).reshape(1, cols)
    interpret = False if jax.default_backend() == "tpu" else pltpu.InterpretParams()
    return pl.pallas_call(
        functools.partial(_kernel, block_rows=block_rows, cols=cols),
        out_shape=jax.ShapeDtypeStruct((rows, cols), jnp.bfloat16),
        grid=(rows // block_rows,),
        in_specs=[
            pl.BlockSpec((block_rows, cols), lambda i: (i, 0)),
            pl.BlockSpec((1, cols), lambda i: (0, 0)),
        ],
        out_specs=pl.BlockSpec((block_rows, cols), lambda i: (i, 0)),
        interpret=interpret,
    )(x, w1)


def run(x, weight):
    rows, cols = x.shape
    if (rows >= _MIN_ROWS and rows % _BLOCK_ROWS == 0 and cols % _LANES == 0
            and x.dtype == jnp.bfloat16):
        return _pallas(x, weight)
    return _xla(x, weight)

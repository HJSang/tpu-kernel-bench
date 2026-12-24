"""Fused residual add + LlamaRMSNorm for TPU v7x.

Large row counts: one single-pass Pallas kernel (residual and x are read from HBM once, h and out are
written once; the XLA baseline makes a second pass over h for the normalization). Small or irregular
shapes keep the baseline's XLA path.
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-5
LANES = 128         # lanes per vector register
CHUNK = 16          # rows normalized together: one packed bf16 register of sublanes
BLOCK_ROWS = 256    # rows per grid step: 2 MiB per operand, 16 MiB of double-buffered blocks
MIN_PALLAS_ROWS = 1024
VMEM_LIMIT = 40 * 1024 * 1024


def _xla(residual, x, weight):
    h = (residual + x).astype(jnp.bfloat16)
    hf = h.astype(jnp.float32)
    normed = hf * jax.lax.rsqrt(jnp.mean(hf * hf, axis=-1, keepdims=True) + EPS)
    return weight * normed.astype(jnp.bfloat16), h


def _kernel(r_ref, x_ref, w_ref, out_ref, h_ref, wb_ref, *, block_rows, hidden, chunk):
    n_tiles = hidden // LANES
    inv_n = 1.0 / hidden

    # The weight row, replicated over a register's sublanes, so each use below is a plain load.
    for t in range(n_tiles):
        cols = pl.ds(t * LANES, LANES)
        wb_ref[:, cols] = jnp.broadcast_to(w_ref[:, cols], (chunk, LANES))

    for i in range(0, block_rows, chunk):
        rows = pl.ds(i, chunk)

        # Pass 1 (register tile by register tile): h = residual + x, stored, and its sum of squares
        # folded pairwise over the lane tiles (depth-first, so few partial sums are live).
        def sum_sq(lo, hi):
            if hi - lo == 1:
                cols = pl.ds(lo * LANES, LANES)
                h = r_ref[rows, cols] + x_ref[rows, cols]      # bf16 add == bf16(residual + x)
                h_ref[rows, cols] = h
                hf = h.astype(jnp.float32)
                return hf * hf
            mid = (lo + hi) // 2
            return sum_sq(lo, mid) + sum_sq(mid, hi)

        acc = sum_sq(0, n_tiles)                               # (chunk, LANES) f32
        ss = jnp.sum(acc, axis=-1, keepdims=True)              # (chunk, 1) f32
        scale = jax.lax.rsqrt(ss * inv_n + EPS)
        scale = jnp.broadcast_to(scale, (chunk, LANES))

        # Pass 2: reread h from its VMEM output block, normalize in f32, round to bf16, apply weight.
        for t in range(n_tiles):
            cols = pl.ds(t * LANES, LANES)
            hf = h_ref[rows, cols].astype(jnp.float32)
            normed = (hf * scale).astype(jnp.bfloat16)
            out_ref[rows, cols] = wb_ref[:, cols] * normed


def _pallas(residual, x, weight, block_rows, chunk):
    rows, hidden = residual.shape
    kernel = functools.partial(_kernel, block_rows=block_rows, hidden=hidden, chunk=chunk)
    row_block = pl.BlockSpec((block_rows, hidden), lambda i: (i, 0))
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    out, h = pl.pallas_call(
        kernel,
        grid=(rows // block_rows,),
        in_specs=[row_block, row_block, pl.BlockSpec((1, hidden), lambda i: (0, 0))],
        out_specs=[row_block, row_block],
        out_shape=[jax.ShapeDtypeStruct((rows, hidden), jnp.bfloat16),
                   jax.ShapeDtypeStruct((rows, hidden), jnp.bfloat16)],
        scratch_shapes=[pltpu.VMEM((chunk, hidden), jnp.bfloat16)],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",),
                                             vmem_limit_bytes=VMEM_LIMIT),
        **kwargs,
    )(residual, x, weight.reshape(1, hidden))
    return out, h


def run(residual, x, weight):
    rows, hidden = residual.shape
    bf16 = jnp.dtype(jnp.bfloat16)
    if (rows >= MIN_PALLAS_ROWS and rows % BLOCK_ROWS == 0 and hidden % LANES == 0
            and residual.dtype == bf16 and x.dtype == bf16 and weight.dtype == bf16):
        return _pallas(residual, x, weight, BLOCK_ROWS, CHUNK)
    return _xla(residual, x, weight)

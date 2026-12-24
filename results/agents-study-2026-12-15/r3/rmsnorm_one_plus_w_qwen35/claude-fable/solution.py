"""Qwen3.5 RMSNorm with (1 + weight): single-pass Pallas kernel for large row counts.

The XLA baseline reads x from HBM twice (one fusion for the row reduction, one for the scaling). For the
memory-bound prefill shape this kernel streams each row block through VMEM once: the sum of squares and
the scaled output are both computed from the block while it sits in VMEM. Small / odd row counts keep the
baseline's XLA path (it cannot be beaten by a kernel launch at ~3 us).
"""
import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6
LANES = 128
CHUNK = 16          # rows handled together: one bf16 (16, 128) tile per column group
NACC = 8            # independent accumulators (short dependency chains for the row sum)
MAX_BLOCK_ROWS = 512
MIN_PALLAS_ROWS = 1024


def _xla_run(x, weight):
    xf = x.astype(jnp.float32)
    normed = xf * lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return (normed * (1.0 + weight.astype(jnp.float32))).astype(jnp.bfloat16)


def _kernel(x_ref, w_ref, o_ref, *, block_rows, width):
    ncols = width // LANES
    inv_n = 1.0 / width
    for r in range(0, block_rows, CHUNK):
        rows = slice(r, r + CHUNK)
        # Pass 1 (VMEM only): sum of squares per row, kept as (CHUNK, 128) partial sums.
        accs = [None] * NACC
        for c in range(ncols):
            xf = x_ref[rows, c * LANES:(c + 1) * LANES].astype(jnp.float32)
            sq = xf * xf
            k = c % NACC
            accs[k] = sq if accs[k] is None else accs[k] + sq
        parts = [a for a in accs if a is not None]
        while len(parts) > 1:
            nxt = [parts[i] + parts[i + 1] for i in range(0, len(parts) - 1, 2)]
            if len(parts) % 2:
                nxt.append(parts[-1])
            parts = nxt
        ss = jnp.sum(parts[0], axis=1, keepdims=True)            # (CHUNK, 1)
        scale = lax.rsqrt(ss * inv_n + EPS)
        scale_b = jnp.broadcast_to(scale, (CHUNK, LANES))
        # Pass 2 (VMEM only): scale, apply (1 + w), cast once.
        for c in range(ncols):
            cols = slice(c * LANES, (c + 1) * LANES)
            xf = x_ref[rows, cols].astype(jnp.float32)
            o_ref[rows, cols] = ((xf * scale_b) * w_ref[:, cols]).astype(jnp.bfloat16)


def _pallas_run(x, weight, block_rows):
    rows, width = x.shape
    w1 = 1.0 + weight.astype(jnp.float32)
    wb = jnp.broadcast_to(w1[None, :], (CHUNK, width))
    extra = {}
    if jax.default_backend() != "tpu":
        extra["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        functools.partial(_kernel, block_rows=block_rows, width=width),
        out_shape=jax.ShapeDtypeStruct((rows, width), jnp.bfloat16),
        grid=(rows // block_rows,),
        in_specs=[
            pl.BlockSpec((block_rows, width), lambda i: (i, 0)),
            pl.BlockSpec((CHUNK, width), lambda i: (0, 0)),
        ],
        out_specs=pl.BlockSpec((block_rows, width), lambda i: (i, 0)),
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=48 * 1024 * 1024),
        **extra,
    )(x, wb)


def _block_rows(rows):
    b = MAX_BLOCK_ROWS
    while b >= CHUNK:
        if rows % b == 0:
            return b
        b //= 2
    return 0


def run(x, weight):
    rows, width = x.shape
    if rows >= MIN_PALLAS_ROWS and width % LANES == 0:
        b = _block_rows(rows)
        if b >= 128:
            return _pallas_run(x, weight, b)
    return _xla_run(x, weight)

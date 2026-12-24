"""Gemma 3 RMSNorm with (1 + weight): single-pass Pallas kernel for the large, wide prefill norm.

XLA's plain-JAX program streams x from HBM twice (reduce pass, then scale pass). For the memory-bound
wide prefill shape the kernel below reads each block once into VMEM, computes the float32 sum of squares,
the rsqrt scale and the (1 + weight) multiply there, and writes bf16 once. Other shapes keep the XLA path.
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6
LANES = 128
GROUP = 32  # rows per in-kernel loop iteration (two bf16 vector tiles of rows)
BLOCK_ROWS = 512  # rows per pipelined block: 5.5 MB bf16 at hidden 5376, 22 MB double-buffered in + out
VMEM_LIMIT = 48 * 1024 * 1024


def _xla(x, weight):
    xf = x.astype(jnp.float32)
    normed = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return (normed * (1.0 + weight.astype(jnp.float32))).astype(jnp.bfloat16)


def _tree_sum(parts):
    """Balanced pairwise sum: short dependency chains instead of one long accumulator chain."""
    while len(parts) > 1:
        nxt = [parts[i] + parts[i + 1] for i in range(0, len(parts) - 1, 2)]
        if len(parts) % 2:
            nxt.append(parts[-1])
        parts = nxt
    return parts[0]


def _kernel(x_ref, w_ref, o_ref, *, block_rows, hidden, group):
    nchunks = hidden // LANES
    inv_h = 1.0 / hidden

    def body(i, carry):
        rows = pl.ds(pl.multiple_of(i * group, group), group)
        # Pass 1 (VMEM only): float32 sum of squares, vector-tile columns added pairwise, then one
        # reduction across lanes per row group.
        squares = []
        for k in range(nchunks):
            xk = x_ref[rows, k * LANES:(k + 1) * LANES].astype(jnp.float32)
            squares.append(xk * xk)
        ss = jnp.sum(_tree_sum(squares), axis=1, keepdims=True)
        scale = jax.lax.rsqrt(ss * inv_h + EPS)
        scale = jnp.broadcast_to(scale, (group, LANES))
        # Pass 2 (VMEM only): x * rsqrt(mean + eps) * (1 + w), all float32, one bf16 rounding.
        for k in range(nchunks):
            cols = slice(k * LANES, (k + 1) * LANES)
            xk = x_ref[rows, cols].astype(jnp.float32)
            o_ref[rows, cols] = ((xk * scale) * w_ref[:, cols]).astype(jnp.bfloat16)
        return carry

    jax.lax.fori_loop(0, block_rows // group, body, 0)


def _pallas(x, weight, block_rows=BLOCK_ROWS, group=GROUP):
    rows, hidden = x.shape
    # (1 + w) in float32, replicated over one row group so the kernel multiplies full vector tiles.
    w1 = jnp.broadcast_to((1.0 + weight.astype(jnp.float32))[None, :], (group, hidden))
    interpret = {} if jax.default_backend() == "tpu" else {"interpret": pltpu.InterpretParams()}
    return pl.pallas_call(
        functools.partial(_kernel, block_rows=block_rows, hidden=hidden, group=group),
        out_shape=jax.ShapeDtypeStruct((rows, hidden), jnp.bfloat16),
        grid=(rows // block_rows,),
        in_specs=[
            pl.BlockSpec((block_rows, hidden), lambda i: (i, 0)),
            pl.BlockSpec((group, hidden), lambda i: (0, 0)),
        ],
        out_specs=pl.BlockSpec((block_rows, hidden), lambda i: (i, 0)),
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=VMEM_LIMIT),
        **interpret,
    )(x, w1)


def _use_pallas(rows, hidden):
    # Only the large, wide, memory-bound case: many full blocks, lane-aligned hidden, blocks that fit VMEM.
    return (hidden % LANES == 0 and 2048 <= hidden <= 8192
            and rows % BLOCK_ROWS == 0 and rows >= 4 * BLOCK_ROWS)


def run(x, weight):
    rows, hidden = x.shape
    if x.dtype == jnp.bfloat16 and weight.dtype == jnp.bfloat16 and _use_pallas(rows, hidden):
        return _pallas(x, weight)
    return _xla(x, weight)

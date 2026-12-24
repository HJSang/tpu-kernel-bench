"""Fused residual add + LlamaRMSNorm for TPU v7x.

Large aligned shapes: one single-pass Pallas kernel (read residual and x once, write h and out
once; the row statistics are computed on the block while it sits in VMEM). Everything else: the
plain XLA formulation.
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-5
LANES = 128
CHUNK = 16         # rows handled together: one packed bf16 (16, 128) tile per column tile
BLOCK_ROWS = 256   # rows per grid step (2 MiB per bf16 block at hidden 4096)
MIN_ELEMS = 1 << 22  # below this the XLA path is kept
VMEM_BLOCK_BUDGET = 24 << 20  # 4 double-buffered bf16 blocks must fit in this

F32 = jnp.float32
BF16 = jnp.bfloat16


def _xla(residual, x, weight):
    h = (residual + x).astype(BF16)
    hf = h.astype(F32)
    normed = hf * jax.lax.rsqrt(jnp.mean(hf * hf, axis=-1, keepdims=True) + EPS)
    return weight * normed.astype(BF16), h


def _kernel(r_ref, x_ref, w_ref, out_ref, h_ref, wb_ref, *, block_rows, hidden):
    n_tiles = hidden // LANES
    inv_hidden = 1.0 / hidden

    # The weight, broadcast over a chunk of rows, is built once and kept in VMEM.
    @pl.when(pl.program_id(0) == 0)
    def _():
        for j in range(n_tiles):
            cols = slice(j * LANES, (j + 1) * LANES)
            wb_ref[:, cols] = jnp.broadcast_to(w_ref[:, cols].astype(F32), (CHUNK, LANES)).astype(BF16)

    for c in range(block_rows // CHUNK):
        rows = slice(c * CHUNK, (c + 1) * CHUNK)
        # Pass A: h = bf16(residual + x), stored; sum of squares of the rounded h in f32.
        accs = [None, None]
        for j in range(n_tiles):
            cols = slice(j * LANES, (j + 1) * LANES)
            h = r_ref[rows, cols] + x_ref[rows, cols]  # bf16 add, as in the XLA path
            h_ref[rows, cols] = h
            hf = h.astype(F32)
            sq = hf * hf
            k = j & 1
            accs[k] = sq if accs[k] is None else accs[k] + sq
        acc = accs[0] if accs[1] is None else accs[0] + accs[1]
        ss = jnp.sum(acc, axis=1, keepdims=True)
        scale = jnp.broadcast_to(jax.lax.rsqrt(ss * inv_hidden + EPS), (CHUNK, LANES))
        # Pass B: out = weight * bf16(h * scale), the last product in bf16 as in the XLA path.
        for j in range(n_tiles):
            cols = slice(j * LANES, (j + 1) * LANES)
            normed = (h_ref[rows, cols].astype(F32) * scale).astype(BF16)
            out_ref[rows, cols] = wb_ref[:, cols] * normed


def _block_rows(rows, hidden):
    """Rows per grid step for the Pallas path, or None to keep the XLA path."""
    if hidden % LANES or rows % CHUNK or rows * hidden < MIN_ELEMS:
        return None
    br = BLOCK_ROWS
    while br >= CHUNK and (rows % br or 8 * br * hidden * 2 > VMEM_BLOCK_BUDGET):
        br //= 2
    if br < 64 or hidden // LANES > 64:
        return None
    return br


def _pallas(residual, x, weight, br):
    rows, hidden = residual.shape
    row_block = pl.BlockSpec((br, hidden), lambda i: (i, 0))
    extra = {}
    if jax.default_backend() != "tpu":
        extra["interpret"] = pltpu.InterpretParams()
    out, h = pl.pallas_call(
        functools.partial(_kernel, block_rows=br, hidden=hidden),
        grid=(rows // br,),
        in_specs=[row_block, row_block, pl.BlockSpec((1, hidden), lambda i: (0, 0))],
        out_specs=[row_block, row_block],
        out_shape=[jax.ShapeDtypeStruct((rows, hidden), BF16),
                   jax.ShapeDtypeStruct((rows, hidden), BF16)],
        scratch_shapes=[pltpu.VMEM((CHUNK, hidden), BF16)],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",)),
        **extra,
    )(residual, x, weight.reshape(1, hidden))
    return out, h


def run(residual, x, weight):
    rows, hidden = residual.shape
    br = None
    if residual.dtype == BF16 and x.dtype == BF16 and weight.dtype == BF16:
        br = _block_rows(rows, hidden)
    if br is None:
        return _xla(residual, x, weight)
    return _pallas(residual, x, weight, br)

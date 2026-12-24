"""RMSNorm (eps 1e-6), HF Qwen3 / DeepSeek-V3 form: weight * bf16(x * rsqrt(mean(x^2) + eps)).

Two paths, chosen from the static shape only:

* hidden == 128 (the per-head q/k norm, 65536 rows x 128): a single-pass Pallas kernel. A row is exactly
  one sublane of a vector tile, so the sum of squares is a lane reduction whose result stays in place
  (keepdims) and feeds the scale directly: x is read from HBM once instead of twice, and the row
  statistics never leave their tile (XLA materialises a [rows] vector and broadcasts it back).
* everything else: the plain-JAX baseline computation, unchanged (XLA is already at HBM bandwidth there).

Precision is the contract's: float32 statistics, the normalised row rounded to bf16, then the bf16
product with the weight (done as an exact float32 product of two bf16 values, rounded once to bf16).
"""
import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6
LANES = 128
CHUNK = 64          # rows per inner-loop iteration: 8 float32 tiles (4 bf16 tiles)
BLOCK_ROWS = 4096   # rows per pipelined block: 1 MiB of bf16, 4 MiB of VMEM with double buffering


def _xla(x, weight):
    xf = x.astype(jnp.float32)
    normed = xf * lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return weight * normed.astype(jnp.bfloat16)


def _kernel(x_ref, w_ref, o_ref, *, chunks, inv_hidden):
    wf = w_ref[...].astype(jnp.float32)  # (1, 128), broadcast over the rows of a chunk

    def body(i, carry):
        r0 = pl.multiple_of(i * CHUNK, CHUNK)
        xf = x_ref[pl.ds(r0, CHUNK), :].astype(jnp.float32)
        ss = jnp.sum(xf * xf, axis=-1, keepdims=True)           # float32 statistics, per row
        scale = lax.rsqrt(ss * inv_hidden + EPS)
        normed = (xf * scale).astype(jnp.bfloat16).astype(jnp.float32)  # HF rounds to bf16 here
        o_ref[pl.ds(r0, CHUNK), :] = (normed * wf).astype(jnp.bfloat16)  # exact product, one rounding
        return carry

    lax.fori_loop(0, chunks, body, 0)


def _rows128(x, weight):
    rows, hidden = x.shape
    block_rows = BLOCK_ROWS if rows % BLOCK_ROWS == 0 else rows
    interpret = pltpu.InterpretParams() if jax.default_backend() != "tpu" else False
    return pl.pallas_call(
        functools.partial(_kernel, chunks=block_rows // CHUNK, inv_hidden=1.0 / hidden),
        out_shape=jax.ShapeDtypeStruct((rows, hidden), jnp.bfloat16),
        grid=(rows // block_rows,),
        in_specs=[
            pl.BlockSpec((block_rows, hidden), lambda i: (i, 0)),
            pl.BlockSpec((1, hidden), lambda i: (0, 0)),
        ],
        out_specs=pl.BlockSpec((block_rows, hidden), lambda i: (i, 0)),
        interpret=interpret,
    )(x, weight.reshape(1, hidden))


def run(x, weight):
    rows, hidden = x.shape
    if (hidden == LANES and x.dtype == jnp.bfloat16 and weight.dtype == jnp.bfloat16
            and rows % CHUNK == 0 and (rows % BLOCK_ROWS == 0 or rows <= BLOCK_ROWS)):
        return _rows128(x, weight)
    return _xla(x, weight)

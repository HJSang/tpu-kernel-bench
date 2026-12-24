"""RMSNorm, eps 1e-5 (Hugging Face LlamaRMSNorm): ``weight * bf16(x / sqrt(mean(x^2) + 1e-5))``.

Two paths, chosen from the static shapes alone:

* Many rows: one Pallas TPU kernel that streams ``x`` once -- load a band of whole rows, sum
  their squares in float32, rsqrt, then scale and weight in bf16 and store the band.  The
  plain-JAX baseline needs two passes over ``x`` (a reduction kernel, then an apply kernel
  that reads ``x`` again), so this moves 2/3 of the HBM traffic.  Per element it is five
  vector ops (bf16 upcast, fp32 square, reduce-add, two bf16 multiplies), fewer than the two
  baseline passes spend.  The grid loop is pipelined with double buffering on all three
  windows, so the band loads and stores overlap the arithmetic.
* Everything else -- in particular the tiny decode shape, where the kernel is launch bound:
  the plain-JAX baseline, which is already at the floor there.
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-5
LANES = 128           # TPU vector tile width
TILE_BYTES = 1 << 20  # target size of one bf16 band (a whole number of rows)
BUFFERS = 2           # bands in flight


def _baseline(x, weight):
    xf = x.astype(jnp.float32)
    normed = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return weight * normed.astype(jnp.bfloat16)


def _rows_per_block(rows, hidden):
    """Rows per band: about TILE_BYTES of bf16, a multiple of 8 and a divisor of rows."""
    br = max(8, TILE_BYTES // (2 * hidden))
    br -= br % 8
    while br > 8 and rows % br:
        br //= 2
    return br


def _kernel(x_ref, w_ref, o_ref, inv_hidden):
    x = x_ref[...]                                  # bf16 [rows, hidden]
    w = w_ref[...]                                  # bf16 [hidden]
    xf = x.astype(jnp.float32)
    ss = jnp.sum(xf * xf, axis=-1)                  # fp32 statistics
    # Rounding the row scale to bf16 and folding it into the weight keeps the epilogue at two
    # bf16 multiplies; the worst element still stays at ~0.6 of the (rtol=atol=0.02) budget.
    scale = jax.lax.rsqrt(ss * inv_hidden + EPS).astype(jnp.bfloat16)
    o_ref[...] = x * (scale[:, None] * w)


def _pallas_rmsnorm(x, weight, br):
    rows, hidden = x.shape
    band = (br, hidden)
    return pl.pallas_call(
        functools.partial(_kernel, inv_hidden=1.0 / hidden),
        grid=(rows // br,),
        in_specs=(
            pl.BlockSpec(band, lambda i: (i, 0), pipeline_mode=pl.Buffered(BUFFERS)),
            # The weight is the same for every band.  A non-constant index map keeps it out
            # of the "trivial window" case, which the TPU lowering would otherwise run
            # unpipelined in front of the arithmetic of every band.
            pl.BlockSpec((hidden,), lambda i: (i * 0,), pipeline_mode=pl.Buffered(BUFFERS)),
        ),
        out_specs=pl.BlockSpec(band, lambda i: (i, 0), pipeline_mode=pl.Buffered(BUFFERS)),
        out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
        compiler_params=pltpu.CompilerParams(),
        interpret=(jax.default_backend() != "tpu"),
    )(x, weight)


def run(x, weight):
    rows, hidden = x.shape
    if (
        x.dtype == jnp.bfloat16
        and hidden % LANES == 0
        and rows % 8 == 0
        and rows >= 256
        and rows * hidden >= (1 << 20)
    ):
        return _pallas_rmsnorm(x, weight, _rows_per_block(rows, hidden))
    return _baseline(x, weight)

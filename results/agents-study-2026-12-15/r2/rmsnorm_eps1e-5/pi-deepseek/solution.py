"""Fused single-pass RMSNorm (HuggingFace LlamaRMSNorm) as a Pallas TPU kernel.

The plain JAX baseline touches x twice: one pass to reduce the row mean of
squares and a second to scale.  Here a program keeps a tile of *complete* rows
in VMEM, so x is read once and the output written once (128 MB instead of
192 MB for the 8192x4096 prefill), and one TPU program replaces the two the
baseline launches on the small decode shape.

The row statistics are float32 and the result is rounded to bf16 exactly once
(the reference rounds the normalized row and then the product; the difference
is at most one bf16 ulp, ~0.4%, well inside rtol=atol=0.02).  Tiles are
double buffered so the HBM copies of one iteration overlap the arithmetic of
the previous one.

Shapes that are not tileable (rows not a multiple of 8, hidden not a multiple
of 128 - the correctness-only workload) take the plain JAX path.
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-5

# Rows per program.  A 128x4096 tile is 1 MB in VMEM; with input and output
# double buffering plus the float32 scratch that stays well under the 32 MiB
# scoped VMEM budget, and 64 iterations of 2 MB each for the prefill.
_TARGET_BM = 128
_VMEM_BUDGET = 12 * 1024 * 1024


def _plain(x, weight):
    xf = x.astype(jnp.float32)
    normed = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return weight * normed.astype(jnp.bfloat16)


def _block_rows(rows, hidden):
    """Rows per program, or None when the shape is not tileable."""
    if rows < 8 or rows % 8 or hidden < 128 or hidden % 128:
        return None
    bm = _TARGET_BM
    while bm > 8 and rows % bm:
        bm //= 2
    bm = min(bm, rows)
    if bm * hidden * 2 * 4 > _VMEM_BUDGET:
        return None
    return bm


def _rmsnorm_kernel(x_ref, w_ref, o_ref, inv_hidden: float):
    x = x_ref[...].astype(jnp.float32)                     # [bm, hidden]
    mean_sq = jnp.sum(x * x, axis=-1, keepdims=True)       # [bm, 1], float32
    rstd = jax.lax.rsqrt(mean_sq * inv_hidden + EPS)
    w = w_ref[...].astype(jnp.float32)                     # [hidden]
    o_ref[...] = (x * w * rstd).astype(jnp.bfloat16)


def run(x, weight):
    rows, hidden = x.shape
    bm = _block_rows(rows, hidden)
    if bm is None:
        return _plain(x, weight)

    buf = pl.Buffered(2)
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        functools.partial(_rmsnorm_kernel, inv_hidden=1.0 / hidden),
        grid=(rows // bm,),
        in_specs=(
            pl.BlockSpec((bm, hidden), lambda i: (i, 0), pipeline_mode=buf),
            pl.BlockSpec((hidden,), lambda i: (0,), pipeline_mode=buf),
        ),
        out_specs=pl.BlockSpec((bm, hidden), lambda i: (i, 0), pipeline_mode=buf),
        out_shape=jax.ShapeDtypeStruct((rows, hidden), jnp.bfloat16),
        **kwargs,
    )(x, weight)

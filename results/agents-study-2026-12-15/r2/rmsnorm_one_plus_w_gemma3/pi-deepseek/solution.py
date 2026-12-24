"""Gemma3 RMSNorm (1 + weight), float32 normalization, bf16 out.

Narrow-row, many-row shapes (q/k norm over head_dim) stream through a Pallas TPU
kernel: one row block per pipeline step, deep multi-buffered HBM copies so the
DMA streams stay busy, all math in float32. Everything else uses plain JAX, which
is what the baseline compiles to (kept where it cannot be beaten).
"""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6

# Prefetch depth for input blocks (in flight copies = _IN_STAGES - 1).
_IN_STAGES = 8
_OUT_STAGES = 4
_PIPELINE_MAX_H = 256      # only narrow rows: the baseline wastes bandwidth there
_PIPELINE_MIN_ROWS = 4096
_BLOCK_ELEMS = 32768       # elements per pipeline step (~64 KiB of bf16)


def _plain(x, weight):
    xf = x.astype(jnp.float32)
    normed = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return (normed * (1.0 + weight.astype(jnp.float32))).astype(jnp.bfloat16)


def _pipeline(x, weight, bm):
    rows, hidden = x.shape
    inv_h = 1.0 / hidden
    steps = rows // bm

    def body(x_ref, w_ref, o_ref):
        xf = x_ref[...].astype(jnp.float32)
        ss = jnp.sum(xf * xf, axis=-1)
        scale = jax.lax.rsqrt(ss * inv_h + EPS)
        wf = w_ref[...].astype(jnp.float32) + 1.0
        o_ref[...] = (xf * scale[:, None] * wf[None, :]).astype(jnp.bfloat16)

    def kernel(x_ref, w_ref, o_ref):
        pltpu.emit_pipeline(
            body,
            grid=(steps,),
            in_specs=[
                pl.BlockSpec((bm, hidden), lambda i: (i, 0),
                             pipeline_mode=pl.Buffered(_IN_STAGES)),
                pl.BlockSpec((hidden,), lambda i: (0,),
                             pipeline_mode=pl.Buffered(1)),
            ],
            out_specs=pl.BlockSpec((bm, hidden), lambda i: (i, 0),
                                   pipeline_mode=pl.Buffered(_OUT_STAGES)),
        )(x_ref, w_ref, o_ref)

    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((rows, hidden), jnp.bfloat16),
        grid=(1,),
        in_specs=[pl.BlockSpec(), pl.BlockSpec()],
        out_specs=pl.BlockSpec(),
        compiler_params=pltpu.CompilerParams(),
        **kwargs,
    )(x, weight)


def _block_rows(rows, hidden):
    """Rows per pipeline step, or None to stay on the plain-JAX path."""
    if hidden % 128 or hidden > _PIPELINE_MAX_H or rows < _PIPELINE_MIN_ROWS:
        return None
    bm = 8
    while bm * 2 * hidden <= _BLOCK_ELEMS and rows % (bm * 2) == 0:
        bm *= 2
    return bm


def run(x, weight):
    rows, hidden = x.shape
    bm = _block_rows(rows, hidden)
    if bm is None or rows % bm:
        return _plain(x, weight)
    return _pipeline(x, weight, bm)

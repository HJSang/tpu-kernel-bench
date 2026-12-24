"""Fused residual add + LlamaRMSNorm as a single row-tiled Pallas TPU kernel.

One pass over HBM: read residual, x (and the tiny weight), write out and h.
"""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-5


def _kernel(r_ref, x_ref, w_ref, out_ref, h_ref):
    h = (r_ref[...].astype(jnp.float32) + x_ref[...].astype(jnp.float32)).astype(jnp.bfloat16)
    h_ref[...] = h
    hf = h.astype(jnp.float32)
    ms = jnp.mean(hf * hf, axis=-1, keepdims=True)
    normed = (hf * jax.lax.rsqrt(ms + EPS)).astype(jnp.bfloat16)
    w = w_ref[...].astype(jnp.float32)
    out_ref[...] = (normed.astype(jnp.float32) * w).astype(out_ref.dtype)


def _block_rows(rows, hidden):
    if rows <= 64:
        # Small (decode-like): a few grid steps so input DMA, compute and output DMA overlap.
        if rows % 16 == 0 and rows >= 32:
            return 16
        return rows
    # Large: ~2 MiB bf16 blocks per array.
    target = max(16, (2 * 1024 * 1024) // (hidden * 2))
    target = (target // 16) * 16
    return min(target, ((rows + 15) // 16) * 16)


@jax.jit
def run(residual, x, weight):
    rows, hidden = residual.shape
    br = _block_rows(rows, hidden)
    grid = (pl.cdiv(rows, br),)
    w2 = weight.reshape(1, hidden)
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    row_spec = pl.BlockSpec((br, hidden), lambda i: (i, 0))
    out, h = pl.pallas_call(
        _kernel,
        grid=grid,
        in_specs=[row_spec, row_spec, pl.BlockSpec((1, hidden), lambda i: (0, 0))],
        out_specs=[row_spec, row_spec],
        out_shape=[
            jax.ShapeDtypeStruct((rows, hidden), jnp.bfloat16),
            jax.ShapeDtypeStruct((rows, hidden), jnp.bfloat16),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=56 * 1024 * 1024,
        ),
        **kwargs,
    )(residual, x, w2)
    return out, h

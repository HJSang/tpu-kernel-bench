"""Fused residual add + LlamaRMSNorm as a single Pallas TPU kernel.

One pass over HBM: read residual and x, write h and out (4 bf16 arrays), with
row blocks pipelined by BlockSpec double buffering.
"""
import functools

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
    out_ref[...] = (w_ref[...].astype(jnp.float32) * normed.astype(jnp.float32)).astype(jnp.bfloat16)


def _block_rows(rows, hidden):
    if rows <= 64:
        if rows % 32 == 0 and rows >= 64:
            return 32
        return rows
    # ~2 MiB per bf16 block at hidden=4096.
    target = max(8, (256 * 4096) // max(hidden, 1))
    for br in (512, 256, 128, 64, 32, 16, 8):
        if br <= target and rows % br == 0:
            return br
    return rows if rows <= target else 256  # ragged last block is masked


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

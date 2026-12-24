"""Fused residual add + LlamaRMSNorm as a single-pass Pallas TPU kernel.

Reads residual and x once, writes h and out once (the memory-bound minimum).
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-5


def _kernel(r_ref, x_ref, w_ref, out_ref, h_ref, *, chunk, n_chunks, hidden):
    w = w_ref[...].astype(jnp.float32)  # (1, hidden)
    inv_n = 1.0 / hidden

    def body(i, carry):
        if n_chunks == 1:
            sl = slice(None)
        else:
            sl = pl.ds(pl.multiple_of(i * chunk, chunk), chunk)
        s = r_ref[sl, :].astype(jnp.float32) + x_ref[sl, :].astype(jnp.float32)
        h = s.astype(jnp.bfloat16)
        h_ref[sl, :] = h
        hf = h.astype(jnp.float32)
        ms = jnp.sum(hf * hf, axis=-1, keepdims=True) * inv_n
        normed = (hf * jax.lax.rsqrt(ms + EPS)).astype(jnp.bfloat16).astype(jnp.float32)
        out_ref[sl, :] = (w * normed).astype(out_ref.dtype)
        return carry

    if n_chunks == 1:
        body(0, 0)
    else:
        jax.lax.fori_loop(0, n_chunks, body, 0)


def _pick_block(rows):
    if rows >= 4096 and rows % 256 == 0:
        return 256, 32
    if rows % 16 == 0 and rows >= 64:
        return 16, 16
    return rows, rows  # single full block (handles odd shapes)


def run(residual, x, weight):
    rows, hidden = residual.shape
    block, chunk = _pick_block(rows)
    n_chunks = block // chunk
    grid = (pl.cdiv(rows, block),)
    kernel = functools.partial(_kernel, chunk=chunk, n_chunks=n_chunks, hidden=hidden)
    w2 = weight.reshape(1, hidden)
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    row_spec = pl.BlockSpec((block, hidden), lambda i: (i, 0))
    out, h = pl.pallas_call(
        kernel,
        grid=grid,
        in_specs=[row_spec, row_spec, pl.BlockSpec((1, hidden), lambda i: (0, 0))],
        out_specs=[row_spec, row_spec],
        out_shape=[
            jax.ShapeDtypeStruct((rows, hidden), jnp.bfloat16),
            jax.ShapeDtypeStruct((rows, hidden), jnp.bfloat16),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=48 * 1024 * 1024,
        ),
        **kwargs,
    )(residual, x, w2)
    return out, h

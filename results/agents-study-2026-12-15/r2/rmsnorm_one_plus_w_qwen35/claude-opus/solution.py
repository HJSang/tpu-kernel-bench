"""Zero-centered RMSNorm (Qwen3.5) as a row-tiled Pallas TPU kernel.

One HBM read of x, one HBM write of out; weight block stays resident (constant index map).
Inside a block, rows are processed in small sub-chunks so f32 temporaries stay near vregs.
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6


def _kernel(x_ref, w_ref, o_ref, w_s, *, chunk, n_chunks, hidden):
    # (1 + w) in f32, pre-broadcast to the chunk height once per grid step.
    w_s[...] = jnp.broadcast_to(1.0 + w_ref[...].astype(jnp.float32), w_s.shape)
    inv_h = 1.0 / hidden

    def body(i, carry):
        r = pl.multiple_of(i * chunk, chunk)
        xf = x_ref[pl.ds(r, chunk), :].astype(jnp.float32)
        ms = jnp.sum(xf * xf, axis=-1, keepdims=True) * inv_h
        inv = jax.lax.rsqrt(ms + EPS)
        o_ref[pl.ds(r, chunk), :] = ((xf * inv) * w_s[...]).astype(o_ref.dtype)
        return carry

    if n_chunks == 1:
        body(0, 0)
    else:
        jax.lax.fori_loop(0, n_chunks, body, 0, unroll=min(n_chunks, 2))


def _pick(rows):
    # (block_rows, chunk)
    if rows >= 4096 and rows % 256 == 0:
        return 256, 16
    if rows >= 256 and rows % 128 == 0:
        return 128, 16
    if rows % 32 == 0 and rows >= 64:
        return rows // 2, 16
    return rows, rows


def run(x, weight):
    rows, hidden = x.shape
    br, chunk = _pick(rows)
    if br % chunk:
        chunk = br
    grid = (pl.cdiv(rows, br),)
    w2 = weight.reshape(1, hidden)
    kw = {}
    if jax.default_backend() != "tpu":
        kw["interpret"] = pltpu.InterpretParams()
    kernel = functools.partial(_kernel, chunk=chunk, n_chunks=br // chunk, hidden=hidden)
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((rows, hidden), x.dtype),
        grid=grid,
        in_specs=[
            pl.BlockSpec((br, hidden), lambda i: (i, 0)),
            pl.BlockSpec((1, hidden), lambda i: (0, 0)),
        ],
        out_specs=pl.BlockSpec((br, hidden), lambda i: (i, 0)),
        scratch_shapes=[pltpu.VMEM((chunk, hidden), jnp.float32)],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=48 * 1024 * 1024,
        ),
        cost_estimate=pl.CostEstimate(
            flops=4 * rows * hidden,
            transcendentals=rows,
            bytes_accessed=2 * rows * hidden * 2 + hidden * 2,
        ),
        **kw,
    )(x, w2)

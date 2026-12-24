"""RMSNorm forward + VJP as one fused single-pass Pallas TPU kernel.

The XLA baseline streams x and dy from HBM three times (row statistics, elementwise outputs, dweight).
Here each block of rows is DMA'd into VMEM once, and the row statistics, y, dx and the dweight partial
sums are all computed from that one copy, so HBM traffic is the minimum: read x, dy; write y, dx.
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6
LANES = 128
CHUNK = 16  # rows per inner-loop step: one packed bf16 tile row, two f32 tile rows
MAX_BLOCK = 512  # rows per grid step: 4 arrays * 2 buffers * 512 * 2560 * 2 B = 21 MiB of VMEM


def _plain(x, weight, dy):
    xf = x.astype(jnp.float32)
    rstd = jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    normed = xf * rstd
    y = weight * normed.astype(jnp.bfloat16)
    g = dy.astype(jnp.float32) * weight
    dx = rstd * g - xf * (rstd ** 3 / x.shape[-1]) * jnp.sum(g * xf, axis=-1, keepdims=True)
    dweight = jnp.sum(dy.astype(jnp.float32) * normed, axis=0)
    return y, dx.astype(jnp.bfloat16), dweight


def _kernel(x_ref, w_ref, dy_ref, y_ref, dx_ref, acc_ref, *, block, hidden):
    inv_h = 1.0 / hidden
    groups = [pl.ds(k, LANES) for k in range(0, hidden, LANES)]  # one vector register of lanes each

    @pl.when(pl.program_id(0) == 0)
    def _():
        acc_ref[...] = jnp.zeros((CHUNK, hidden), jnp.float32)

    def body(i, carry):
        rows = pl.ds(pl.multiple_of(i * CHUNK, CHUNK), CHUNK)

        # Pass A over the chunk (already in VMEM): row statistics, one lane group at a time so that
        # every intermediate is consumed at once and nothing wide has to stay live.
        ssq = None
        sgx = None
        for cols in groups:
            xf = x_ref[rows, cols].astype(jnp.float32)
            df = dy_ref[rows, cols].astype(jnp.float32)
            x2 = xf * xf
            gx = (df * w_ref[:, cols]) * xf
            ssq = x2 if ssq is None else ssq + x2
            sgx = gx if sgx is None else sgx + gx
        ssq = jnp.sum(ssq, axis=1, keepdims=True)  # [CHUNK, 1]
        sgx = jnp.sum(sgx, axis=1, keepdims=True)
        r = jax.lax.rsqrt(ssq * inv_h + EPS)
        c = (r * r) * (r * sgx) * inv_h  # r^3 * sum(g*x) / hidden

        # Pass B: y, dx and the dweight partial sums from the same VMEM copy.
        for cols in groups:
            xf = x_ref[rows, cols].astype(jnp.float32)
            df = dy_ref[rows, cols].astype(jnp.float32)
            w = w_ref[:, cols]
            n = xf * r
            y_ref[rows, cols] = (w * n.astype(jnp.bfloat16).astype(jnp.float32)).astype(jnp.bfloat16)
            dx_ref[rows, cols] = ((df * w) * r - xf * c).astype(jnp.bfloat16)
            acc_ref[:, cols] += df * n  # per-sublane partial sums of dweight, folded outside
        return carry

    jax.lax.fori_loop(0, block // CHUNK, body, 0)


def _pick_block(rows):
    """Largest multiple of CHUNK that divides rows and is at most MAX_BLOCK."""
    for block in range(MAX_BLOCK, CHUNK, -CHUNK):
        if rows % block == 0:
            return block
    return CHUNK


def run(x, weight, dy):
    rows, hidden = x.shape
    if rows % CHUNK or hidden % LANES or rows == 0:
        return _plain(x, weight, dy)
    block = _pick_block(rows)
    steps = rows // block
    wf = jnp.broadcast_to(weight.astype(jnp.float32)[None, :], (CHUNK, hidden))
    extra = {} if jax.default_backend() == "tpu" else {"interpret": pltpu.InterpretParams()}
    y, dx, acc = pl.pallas_call(
        functools.partial(_kernel, block=block, hidden=hidden),
        grid=(steps,),
        in_specs=[
            pl.BlockSpec((block, hidden), lambda i: (i, 0)),
            pl.BlockSpec((CHUNK, hidden), lambda i: (0, 0)),
            pl.BlockSpec((block, hidden), lambda i: (i, 0)),
        ],
        out_specs=[
            pl.BlockSpec((block, hidden), lambda i: (i, 0)),
            pl.BlockSpec((block, hidden), lambda i: (i, 0)),
            pl.BlockSpec((CHUNK, hidden), lambda i: (0, 0)),
        ],
        out_shape=[
            jax.ShapeDtypeStruct((rows, hidden), jnp.bfloat16),
            jax.ShapeDtypeStruct((rows, hidden), jnp.bfloat16),
            jax.ShapeDtypeStruct((CHUNK, hidden), jnp.float32),
        ],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",)),
        **extra,
    )(x, wf, dy)
    return y, dx, jnp.sum(acc, axis=0)

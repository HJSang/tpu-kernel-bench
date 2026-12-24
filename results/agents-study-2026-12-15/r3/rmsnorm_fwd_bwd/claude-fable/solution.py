"""RMSNorm forward + VJP for TPU v7x: one fused Pallas pass over HBM.

The plain-JAX baseline streams x / dy from HBM several times (one fusion per reduction and per
output).  Here every row block is DMA'd into VMEM once, and y, dx and the dweight partial sums are
produced from that single copy: 2 array reads + 2 array writes in total.

Inside a block the kernel walks 16-row chunks (one bf16 tile row) and 128-lane column tiles, so every
value it touches is one or two vector registers and nothing spills:
  pass 1 per chunk: float32 sum(x^2) and sum(dy*w*x) per row (4 independent accumulators, then one
                    lane reduction each);
  pass 2 per chunk: y = bf16(w * bf16(x*r)), dx = bf16(r*(dy*w) - x*c), and dy*(x*r) added into a
                    (16, hidden) float32 accumulator that is reduced over its rows once, at the last
                    grid step.
"""
import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6
LANES = 128
CHUNK = 16  # rows per inner step: one (16, 128) bf16 tile = two (8, 128) float32 tiles
NACC = 4  # independent accumulators for the per-row reductions (short dependency chains)


def _baseline(x, weight, dy):
    xf = x.astype(jnp.float32)
    rstd = lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    normed = xf * rstd
    y = weight * normed.astype(jnp.bfloat16)
    g = dy.astype(jnp.float32) * weight
    dx = rstd * g - xf * (rstd ** 3 / x.shape[-1]) * jnp.sum(g * xf, axis=-1, keepdims=True)
    dweight = jnp.sum(dy.astype(jnp.float32) * normed, axis=0)
    return y, dx.astype(jnp.bfloat16), dweight


def _tree_sum(vals):
    vals = [v for v in vals if v is not None]
    while len(vals) > 1:
        nxt = [vals[i] + vals[i + 1] for i in range(0, len(vals) - 1, 2)]
        if len(vals) % 2:
            nxt.append(vals[-1])
        vals = nxt
    return vals[0]


def _kernel(x_ref, w_ref, dy_ref, y_ref, dx_ref, dw_ref, wf_ref, acc_ref, *, block_rows, hidden, nsteps):
    step = pl.program_id(0)
    ntiles = hidden // LANES
    inv_h = 1.0 / hidden
    f32 = jnp.float32
    bf16 = jnp.bfloat16

    @pl.when(step == 0)
    def _init():
        wf_ref[...] = jnp.broadcast_to(w_ref[...], (CHUNK, hidden))
        acc_ref[...] = jnp.zeros((CHUNK, hidden), f32)

    def chunk(c, carry):
        rows = pl.ds(pl.multiple_of(c * CHUNK, CHUNK), CHUNK)

        # Pass 1: per-row float32 statistics.
        ss = [None] * NACC
        gx = [None] * NACC
        for k in range(ntiles):
            cols = pl.ds(k * LANES, LANES)
            xf = x_ref[rows, cols].astype(f32)
            df = dy_ref[rows, cols].astype(f32)
            w = wf_ref[:, cols]
            a = xf * xf
            b = (xf * df) * w
            j = k % NACC
            ss[j] = a if ss[j] is None else ss[j] + a
            gx[j] = b if gx[j] is None else gx[j] + b
        s = jnp.sum(_tree_sum(ss), axis=1, keepdims=True)  # (CHUNK, 1)
        t = jnp.sum(_tree_sum(gx), axis=1, keepdims=True)
        r = lax.rsqrt(s * inv_h + EPS)
        cc = (r * r) * (r * (t * inv_h))
        rb = jnp.broadcast_to(r, (CHUNK, LANES))
        cb = jnp.broadcast_to(cc, (CHUNK, LANES))

        # Pass 2: outputs.
        for k in range(ntiles):
            cols = pl.ds(k * LANES, LANES)
            xf = x_ref[rows, cols].astype(f32)
            df = dy_ref[rows, cols].astype(f32)
            w = wf_ref[:, cols]
            n = xf * rb
            nb = n.astype(bf16).astype(f32)  # HF rounding point: bf16(x * r)
            y_ref[rows, cols] = (nb * w).astype(bf16)  # bf16 x bf16 is exact in f32: one rounding
            dx_ref[rows, cols] = ((df * w) * rb - xf * cb).astype(bf16)
            acc_ref[:, cols] = acc_ref[:, cols] + df * n
        return carry

    lax.fori_loop(0, block_rows // CHUNK, chunk, 0)

    @pl.when(step == nsteps - 1)
    def _finish():
        dw_ref[...] = jnp.sum(acc_ref[...], axis=0, keepdims=True)


def _pick_block_rows(rows):
    for b in (512, 256, 128, 64, 32, 16):
        if rows % b == 0:
            return b
    return None


def _fused(x, weight, dy, block_rows):
    rows, hidden = x.shape
    nsteps = rows // block_rows
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    big = pl.BlockSpec((block_rows, hidden), lambda i: (i, 0))
    vec = pl.BlockSpec((1, hidden), lambda i: (0, 0))
    y, dx, dw = pl.pallas_call(
        functools.partial(_kernel, block_rows=block_rows, hidden=hidden, nsteps=nsteps),
        grid=(nsteps,),
        in_specs=[big, vec, big],
        out_specs=[big, big, vec],
        out_shape=[
            jax.ShapeDtypeStruct((rows, hidden), jnp.bfloat16),
            jax.ShapeDtypeStruct((rows, hidden), jnp.bfloat16),
            jax.ShapeDtypeStruct((1, hidden), jnp.float32),
        ],
        scratch_shapes=[
            pltpu.VMEM((CHUNK, hidden), jnp.float32),
            pltpu.VMEM((CHUNK, hidden), jnp.float32),
        ],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",)),
        **kwargs,
    )(x, weight.astype(jnp.float32).reshape(1, hidden), dy)
    return y, dx, dw.reshape(hidden)


def run(x, weight, dy):
    rows, hidden = x.shape
    block_rows = _pick_block_rows(rows)
    if (
        block_rows is None
        or hidden % LANES != 0
        or x.dtype != jnp.bfloat16
        or dy.dtype != jnp.bfloat16
        or weight.dtype != jnp.bfloat16
    ):
        return _baseline(x, weight, dy)
    return _fused(x, weight, dy, block_rows)

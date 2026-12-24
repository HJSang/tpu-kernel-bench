"""Fused RMSNorm forward and backward for TPU7x."""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


_ROWS = 16
_LANES = 128
_COLS = 2 * _LANES


def _kernel(
    x_ref, w_ref, dy_ref, y_ref, dx_ref, dw_ref,
    w32_ref, x32_ref, dy32_ref, g_ref, r_ref, proj_ref,
):
    block, hidden = x_ref.shape
    inv_h = 1.0 / hidden

    @pl.when(pl.program_id(0) == 0)
    def init():
        w32_ref[...] = w_ref[...].astype(jnp.float32)
        dw_ref[...] = jnp.zeros_like(dw_ref)

    # Stage each stripe in VMEM as we form both row statistics. Keep
    # independent column sums until the final cross-lane reductions.
    @pl.loop(0, block // _ROWS)
    def stats(i):
        rows = pl.ds(i * _ROWS, _ROWS)
        xx = gx = jnp.zeros((_ROWS, _COLS), jnp.float32)
        for j in range(0, hidden, _COLS):
            cols = pl.ds(j, _COLS)
            x = x_ref[rows, cols].astype(jnp.float32)
            dy = dy_ref[rows, cols].astype(jnp.float32)
            g = dy * w32_ref[:, cols]
            xx = xx + x * x
            gx = gx + g * x
            x32_ref[rows, cols] = x
            dy32_ref[rows, cols] = dy
            g_ref[rows, cols] = g

        r_ref[rows, :] = xx[:, :_LANES] + xx[:, _LANES:]
        proj_ref[rows, :] = gx[:, :_LANES] + gx[:, _LANES:]

    # Batch the long-latency lane reductions across the entire block.
    # Reuse the partial-sum buffers for the two row multipliers in
    # dx = r * g - (x * r) * (r**2 * mean(g * x)).
    mean_xx = jnp.sum(r_ref[...], axis=1, keepdims=True) * inv_h
    mean_gx = jnp.sum(proj_ref[...], axis=1, keepdims=True) * inv_h
    inv_rms = jax.lax.rsqrt(mean_xx + 1e-6)
    r_ref[...] = jnp.broadcast_to(inv_rms, (block, _LANES))
    proj_ref[...] = jnp.broadcast_to((inv_rms * inv_rms) * mean_gx, (block, _LANES))

    @pl.loop(0, block // _ROWS)
    def outputs(i):
        rows = pl.ds(i * _ROWS, _ROWS)
        r = jnp.tile(r_ref[rows, :], (1, _COLS // _LANES))
        proj = jnp.tile(proj_ref[rows, :], (1, _COLS // _LANES))
        for j in range(0, hidden, _COLS):
            cols = pl.ds(j, _COLS)
            n = x32_ref[rows, cols] * r
            dx = g_ref[rows, cols] * r - n * proj
            dw_ref[:, cols] = dw_ref[:, cols] + dy32_ref[rows, cols] * n
            y_ref[rows, cols] = n.astype(jnp.bfloat16) * w_ref[:, cols]
            dx_ref[rows, cols] = dx.astype(jnp.bfloat16)


def run(x, weight, dy):
    rows, hidden = x.shape
    block = min(256, pl.cdiv(rows, _ROWS) * _ROWS)
    count = pl.cdiv(rows, block)
    # Zero rows contribute nothing to the weight gradient.
    if rows != count * block:
        pad = ((0, count * block - rows), (0, 0))
        x, dy = jnp.pad(x, pad), jnp.pad(dy, pad)

    # All blocks visit the same weight and accumulator windows. Each
    # accumulator row sums one residue class of rows across the entire grid.
    stream = pl.BlockSpec((block, hidden), lambda i: (i, 0))
    resident = pl.BlockSpec((_ROWS, hidden), lambda i: (0, 0))
    tile = pltpu.VMEM((block, hidden), jnp.float32)
    scale = pltpu.VMEM((block, _LANES), jnp.float32)
    stripe = pltpu.VMEM((_ROWS, hidden), jnp.float32)
    out = jax.ShapeDtypeStruct(x.shape, x.dtype)
    partials = jax.ShapeDtypeStruct((_ROWS, hidden), jnp.float32)
    y, dx, dw = pl.pallas_call(
        _kernel,
        grid=(count,),
        in_specs=(stream, resident, stream),
        out_specs=(stream, stream, resident),
        out_shape=(out, out, partials),
        scratch_shapes=(stripe, tile, tile, tile, scale, scale),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",)),
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else False,
    )(x, jnp.broadcast_to(weight, (_ROWS, hidden)), dy)
    return y[:rows], dx[:rows], jnp.sum(dw, axis=0)

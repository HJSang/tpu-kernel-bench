"""Fused RMSNorm and VJP for full-width blocks of training activations."""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


# One bf16 tile down the rows. Each group shares 20 tiles of weights.
_GROUP = 16
_LANES = 128


def _kernel(x_ref, w_ref, dy_ref, y_ref, dx_ref, dw_ref,
            wf, dw, xf, dyf, g, scale, projection):
    rows, width = x_ref.shape
    groups = rows // _GROUP
    inv_width = 1.0 / width

    @pl.when(pl.program_id(0) == 0)
    def initialize():
        wf[...] = w_ref[...].astype(jnp.float32)
        dw[...] = jnp.zeros(dw.shape, jnp.float32)

    # Keep the expanded operands in VMEM across the row reductions. Fold
    # two lane tiles at a time, giving each sum four 8x128 accumulators.
    @pl.loop(0, groups)
    def statistics(i):
        row = pl.ds(i * _GROUP, _GROUP)
        chunk = 2 * _LANES
        xx = gx = jnp.zeros((_GROUP, chunk), jnp.float32)
        for start in range(0, width, chunk):
            col = pl.ds(start, chunk)
            x = x_ref[row, col].astype(jnp.float32)
            dy = dy_ref[row, col].astype(jnp.float32)
            grad = dy * wf[:, col]
            xf[row, col] = x
            dyf[row, col] = dy
            g[row, col] = grad
            xx = xx + x * x
            gx = gx + grad * x

        r = jax.lax.rsqrt(jnp.sum(xx, axis=1, keepdims=True) * inv_width + 1e-6)
        dot = jnp.sum(gx, axis=1, keepdims=True)
        # Broadcast once per group, then reuse on every column tile.
        scale[row, :] = jnp.broadcast_to(r, (_GROUP, _LANES))
        # dx = r*g - n*(dot*r^2/width), with n shared by all three outputs.
        projection[row, :] = jnp.broadcast_to(
            dot * (r * r * inv_width), (_GROUP, _LANES)
        )

    # Leave dweight striped across 16 rows until the final block. There
    # are no horizontal or vertical reductions in this loop.
    @pl.loop(0, groups)
    def outputs(i):
        row = pl.ds(i * _GROUP, _GROUP)
        r = scale[row, :]
        proj = projection[row, :]
        for start in range(0, width, _LANES):
            col = pl.ds(start, _LANES)
            n = xf[row, col] * r
            dx = g[row, col] * r - n * proj
            dw[:, col] = dw[:, col] + dyf[row, col] * n
            y_ref[row, col] = n.astype(jnp.bfloat16) * w_ref[:, col]
            dx_ref[row, col] = dx.astype(jnp.bfloat16)

    @pl.when(pl.program_id(0) == pl.num_programs(0) - 1)
    def finish():
        dw_ref[...] = jnp.sum(dw[...], axis=0, keepdims=True)


def run(x, weight, dy):
    rows, width = x.shape
    block = 256 if rows >= 256 else 32
    pad = (-rows) % block
    if pad:
        x = jnp.pad(x, ((0, pad), (0, 0)))
        dy = jnp.pad(dy, ((0, pad), (0, 0)))

    tile = (block, width)
    stripe = (_GROUP, width)
    stats = (block, _LANES)
    data_spec = pl.BlockSpec(tile, lambda i: (i, 0))
    w_spec = pl.BlockSpec(stripe, lambda i: (0, 0))
    dw_spec = pl.BlockSpec((1, width), lambda i: (0, 0))
    out = jax.ShapeDtypeStruct(x.shape, x.dtype)
    dw_out = jax.ShapeDtypeStruct((1, width), jnp.float32)
    scratch = [pltpu.VMEM(shape, jnp.float32)
               for shape in (stripe, stripe, tile, tile, tile, stats, stats)]
    options = {} if jax.default_backend() == "tpu" else dict(
        interpret=pltpu.InterpretParams()
    )
    y, dx, dw = pl.pallas_call(
        _kernel,
        out_shape=(out, out, dw_out),
        grid=(x.shape[0] // block,),
        in_specs=(data_spec, w_spec, data_spec),
        out_specs=(data_spec, data_spec, dw_spec),
        scratch_shapes=scratch,
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",)),
        **options,
    )(x, jnp.broadcast_to(weight, stripe), dy)
    return y[:rows], dx[:rows], dw[0]

"""Fused forward and reverse RMSNorm on a single TPU TensorCore."""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _rmsnorm(x_ref, w_ref, dy_ref, y_ref, dx_ref, dw_ref):
    block, width = x_ref.shape
    tile = w_ref.shape[0]
    weight = w_ref[...]
    w = weight.astype(jnp.float32)
    inv_width = 1.0 / width

    # All programs visit the same dw block in order. Keep one independent
    # accumulator per row of the tile to defer the cross-row reduction.
    @pl.when(pl.program_id(0) == 0)
    def init():
        dw_ref[...] = jnp.zeros(dw_ref.shape, jnp.float32)

    @pl.loop(0, block // tile)
    def accumulate(i):
        rows = pl.ds(i * tile, tile)
        x = x_ref[rows, :].astype(jnp.float32)
        dy = dy_ref[rows, :].astype(jnp.float32)
        g = dy * w

        # Both reductions can start before the reciprocal RMS is available.
        ss = jnp.sum(x * x, axis=1, keepdims=True)
        dot = jnp.sum(x * g, axis=1, keepdims=True)
        r = jax.lax.rsqrt(ss * inv_width + 1e-6)
        coeff = (dot * inv_width) * (r * r)
        n = x * r

        # Only the forward path uses the rounded normalized activations.
        y_ref[rows, :] = n.astype(jnp.bfloat16) * weight
        dx_ref[rows, :] = (r * (g - x * coeff)).astype(jnp.bfloat16)
        dw_ref[...] = dw_ref[...] + dy * n


def run(x, weight, dy):
    rows, width = x.shape
    tile = 32
    block = 256 if rows >= 256 else tile
    pad = -rows % block
    if pad:
        # Zero rows contribute nothing to the weight gradient.
        x = jnp.pad(x, ((0, pad), (0, 0)))
        dy = jnp.pad(dy, ((0, pad), (0, 0)))

    w = jnp.broadcast_to(weight, (tile, width))
    chunk = pl.BlockSpec((block, width), lambda i: (i, 0))
    shared = pl.BlockSpec(w.shape, lambda i: (0, 0))
    data = jax.ShapeDtypeStruct(x.shape, x.dtype)
    dw = jax.ShapeDtypeStruct(w.shape, jnp.float32)
    options = {}
    if jax.default_backend() != "tpu":
        options["interpret"] = pltpu.InterpretParams()

    y, dx, partial = pl.pallas_call(
        _rmsnorm,
        out_shape=(data, data, dw),
        grid=(x.shape[0] // block,),
        in_specs=(chunk, shared, chunk),
        out_specs=(chunk, chunk, shared),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",)),
        **options,
    )(x, w, dy)
    return y[:rows], dx[:rows], jnp.sum(partial, axis=0)

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _kernel(residual_ref, x_ref, weight_ref, out_ref, h_ref):
    residual = residual_ref[...].astype(jnp.float32)
    x = x_ref[...].astype(jnp.float32)
    h = (residual + x).astype(jnp.bfloat16)
    h_ref[...] = h
    hf = h.astype(jnp.float32)
    mean_square = jnp.sum(hf * hf, axis=1, keepdims=True) / hf.shape[1]
    normed = (hf * jax.lax.rsqrt(mean_square + 1e-5)).astype(jnp.bfloat16)
    out_ref[...] = weight_ref[...][None, :] * normed


def _fused(residual, x, weight):
    rows, hidden = residual.shape
    block_rows = 8
    shape = (block_rows, hidden)
    grid = (rows // block_rows,)

    def block(index):
        return (index, 0)

    def weight_block(index):
        return (0,)

    specs = [
        pl.BlockSpec(shape, block),
        pl.BlockSpec(shape, block),
        pl.BlockSpec((hidden,), weight_block),
    ]
    out_specs = [pl.BlockSpec(shape, block), pl.BlockSpec(shape, block)]
    interpret = pltpu.InterpretParams() if jax.default_backend() != "tpu" else None
    return pl.pallas_call(
        _kernel,
        grid=grid,
        in_specs=specs,
        out_specs=out_specs,
        out_shape=[jax.ShapeDtypeStruct(residual.shape, residual.dtype),
                   jax.ShapeDtypeStruct(residual.shape, residual.dtype)],
        interpret=interpret,
    )(residual, x, weight)


def run(residual, x, weight):
    rows, hidden = residual.shape
    if hidden == 4096 and rows % 8 == 0:
        return _fused(residual, x, weight)
    h = (residual + x).astype(jnp.bfloat16)
    hf = h.astype(jnp.float32)
    normed = hf * jax.lax.rsqrt(jnp.mean(hf * hf, axis=-1, keepdims=True) + 1e-5)
    return weight * normed.astype(jnp.bfloat16), h

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _kernel(x_ref, weight_ref, out_ref):
    x = x_ref[...].astype(jnp.float32)
    weight = weight_ref[...].astype(jnp.float32)
    mean_square = jnp.sum(x * x, axis=-1, keepdims=True) * (1.0 / 5120.0)
    scale = jax.lax.rsqrt(mean_square + 1e-6)
    out_ref[...] = (x * scale * (1.0 + weight)).astype(jnp.bfloat16)


def run(x, weight):
    rows = x.shape[0]
    if rows <= 64:
        xf = x.astype(jnp.float32)
        normed = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + 1e-6)
        return (normed * (1.0 + weight.astype(jnp.float32))).astype(jnp.bfloat16)
    block_rows = 64
    return pl.pallas_call(
        _kernel,
        grid=(pl.cdiv(rows, block_rows),),
        in_specs=[
            pl.BlockSpec((block_rows, 5120), lambda i: (i, 0)),
            pl.BlockSpec((5120,), lambda i: 0),
        ],
        out_specs=pl.BlockSpec((block_rows, 5120), lambda i: (i, 0)),
        out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else None,
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=64 * 1024 * 1024),
    )(x, weight)

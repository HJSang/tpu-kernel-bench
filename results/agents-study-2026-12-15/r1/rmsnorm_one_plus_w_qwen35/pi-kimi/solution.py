import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6


def _kernel(x_ref, w_ref, out_ref):
    x = x_ref[...].astype(jnp.float32)
    scale = jax.lax.rsqrt(jnp.sum(x * x, axis=1, keepdims=True) / 5120.0 + EPS)
    w = w_ref[...].astype(jnp.float32)
    out_ref[...] = (x * scale * (1.0 + w)[None, :]).astype(jnp.bfloat16)


def run(x, weight):
    rows = x.shape[0]
    if rows == 64:
        block_rows = 64
    elif rows == 8192:
        block_rows = 128
    else:
        block_rows = 8
    grid = (pl.cdiv(rows, block_rows),)
    interpret = None if jax.default_backend() == "tpu" else pltpu.InterpretParams()
    return pl.pallas_call(
        _kernel,
        out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=grid,
            in_specs=[
                pl.BlockSpec((block_rows, 5120), lambda i: (i, 0)),
                pl.BlockSpec((5120,), lambda i: 0),
            ],
            out_specs=pl.BlockSpec((block_rows, 5120), lambda i: (i, 0)),
        ),
        interpret=interpret,
    )(x, weight)

import jax
import jax.numpy as jnp
import jax.experimental.pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6


def _kernel(x_ref, w_ref, out_ref):
    x = x_ref[...].astype(jnp.float32)
    w = w_ref[...].astype(jnp.float32)
    scale = jax.lax.rsqrt(jnp.mean(x * x, axis=1, keepdims=True) + EPS)
    out_ref[...] = (x * scale * (1.0 + w)[None, :]).astype(jnp.bfloat16)


def _pallas(x, weight, rows_per_block):
    rows, hidden = x.shape
    grid = (rows // rows_per_block,)
    block = (rows_per_block, hidden)
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        _kernel,
        out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
        grid_spec=pl.GridSpec(
            grid=grid,
            in_specs=[
                pl.BlockSpec(block, lambda i: (i, 0)),
                pl.BlockSpec((hidden,), lambda i: (0,)),
            ],
            out_specs=pl.BlockSpec(block, lambda i: (i, 0)),
        ),
        **kwargs,
    )(x, weight)


def run(x, weight):
    rows, hidden = x.shape
    if rows > 64 and rows % 64 == 0 and hidden % 128 == 0:
        return _pallas(x, weight, 64)
    xf = x.astype(jnp.float32)
    scale = jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return (xf * scale * (1.0 + weight.astype(jnp.float32))).astype(jnp.bfloat16)

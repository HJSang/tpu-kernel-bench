import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_EPS = 1e-5


def _rms_kernel(x_ref, w_ref, out_ref):
    xb = x_ref[...]
    x = xb.astype(jnp.float32)
    mean_square = jnp.sum(x * x, axis=-1, keepdims=True) / x.shape[-1]
    scale = jax.lax.rsqrt(mean_square + _EPS).astype(jnp.bfloat16)
    normed = xb * scale
    out_ref[...] = normed * w_ref[...]


def run(x, weight):
    rows, hidden = x.shape
    if rows != 8192:
        xf = x.astype(jnp.float32)
        scale = jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + _EPS)
        return weight * (xf * scale).astype(jnp.bfloat16)
    block_rows = 64
    w = weight[None, :]

    def input_spec(index_map):
        return pl.BlockSpec((block_rows, hidden), index_map)

    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        _rms_kernel,
        grid=(rows // block_rows,),
        in_specs=[
            input_spec(lambda i: (i, 0)),
            pl.BlockSpec((1, hidden), lambda i: (0, 0)),
        ],
        out_specs=pl.BlockSpec((block_rows, hidden), lambda i: (i, 0)),
        out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
        **kwargs,
    )(x, w)

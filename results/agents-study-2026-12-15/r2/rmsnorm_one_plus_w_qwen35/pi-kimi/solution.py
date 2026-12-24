import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6
WIDTH = 5120


def _rms_kernel(x_ref, weight_ref, out_ref):
    x = x_ref[...].astype(jnp.float32)
    weight = weight_ref[...].astype(jnp.float32)
    mean_square = jnp.sum(x * x, axis=1) * (1.0 / WIDTH)
    scale = jax.lax.rsqrt(mean_square + EPS)
    out_ref[...] = (x * scale[:, None] * (1.0 + weight)[None, :]).astype(jnp.bfloat16)


def _run_tpu(x, weight):
    rows = x.shape[0]
    block_rows = 64 if rows >= 64 else 8
    grid = ((rows + block_rows - 1) // block_rows,)

    def index_map(i):
        return (i, 0)

    return pl.pallas_call(
        _rms_kernel,
        grid=grid,
        in_specs=[
            pl.BlockSpec((block_rows, WIDTH), index_map),
            pl.BlockSpec((WIDTH,), lambda i: (0,)),
        ],
        out_specs=pl.BlockSpec((block_rows, WIDTH), index_map),
        out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
    )(x, weight)


def _run_cpu(x, weight):
    return pl.pallas_call(
        _rms_kernel,
        grid=(x.shape[0] // 8,),
        in_specs=[
            pl.BlockSpec((8, WIDTH), lambda i: (i, 0)),
            pl.BlockSpec((WIDTH,), lambda i: (0,)),
        ],
        out_specs=pl.BlockSpec((8, WIDTH), lambda i: (i, 0)),
        out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
        interpret=pltpu.InterpretParams(),
    )(x, weight)


def run(x, weight):
    if x.shape[0] % 8:
        xf = x.astype(jnp.float32)
        normed = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
        return (normed * (1.0 + weight.astype(jnp.float32))).astype(jnp.bfloat16)
    if jax.default_backend() == "tpu":
        return _run_tpu(x, weight)
    return _run_cpu(x, weight)

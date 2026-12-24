import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_EPS = 1e-6


def _kernel(x_ref, w_ref, out_ref, hidden):
    x = x_ref[...].astype(jnp.float32)
    w = w_ref[...].astype(jnp.float32)
    sumsq = jnp.sum(x * x, axis=1, keepdims=True)
    scale = jax.lax.rsqrt(sumsq * (1.0 / hidden) + _EPS)
    out_ref[...] = (x * scale * (1.0 + w)).astype(jnp.bfloat16)


def _norm(x, weight, block_rows):
    rows, hidden = x.shape
    w = weight[None, :]
    return pl.pallas_call(
        lambda xr, wr, out: _kernel(xr, wr, out, hidden),
        out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
        grid=(rows // block_rows,),
        in_specs=(
            pl.BlockSpec((block_rows, hidden), lambda i: (i, 0)),
            pl.BlockSpec((1, hidden), lambda i: (0, 0)),
        ),
        out_specs=pl.BlockSpec((block_rows, hidden), lambda i: (i, 0)),
        compiler_params=pltpu.CompilerParams(disable_bounds_checks=True),
        interpret=False if jax.default_backend() == "tpu" else pltpu.InterpretParams(),
        name="gemma3_rmsnorm",
    )(x, w)


def run(x, weight):
    rows, hidden = x.shape
    if hidden == 5376 and rows != 64:
        return _norm(x, weight, 128)
    if hidden == 128 and rows % 1024 == 0:
        return _norm(x, weight, 1024)
    xf = x.astype(jnp.float32)
    normed = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + _EPS)
    return (normed * (1.0 + weight.astype(jnp.float32))).astype(jnp.bfloat16)

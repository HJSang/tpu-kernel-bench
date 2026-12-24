"""Fused RMSNorm for the aligned Llama workloads."""
import jax
import jax.numpy as jnp
import jax.experimental.pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-5


def _kernel(x_ref, weight_ref, out_ref):
    x = x_ref[...].astype(jnp.float32)
    scale = jax.lax.rsqrt(jnp.mean(x * x, axis=1, keepdims=True) + EPS)
    normed = (x * scale).astype(jnp.bfloat16)
    out_ref[...] = weight_ref[...] * normed


def _pallas_rmsnorm(x, weight, rows_per_block):
    rows, hidden = x.shape

    def index(i):
        return i, 0

    return pl.pallas_call(
        _kernel,
        grid=(rows // rows_per_block,),
        in_specs=[
            pl.BlockSpec((rows_per_block, hidden), index),
            pl.BlockSpec((hidden,), lambda i: 0),
        ],
        out_specs=pl.BlockSpec((rows_per_block, hidden), index),
        out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else None,
        compiler_params=pltpu.CompilerParams(),
    )(x, weight)


def run(x, weight):
    rows, hidden = x.shape
    if hidden == 4096 and rows % 256 == 0:
        return _pallas_rmsnorm(x, weight, 256)
    if hidden == 4096 and rows == 64:
        return _pallas_rmsnorm(x, weight, 64)
    xf = x.astype(jnp.float32)
    normed = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return weight * normed.astype(jnp.bfloat16)

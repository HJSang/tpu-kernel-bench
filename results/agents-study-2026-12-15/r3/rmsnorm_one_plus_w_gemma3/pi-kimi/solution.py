"""Fused Pallas RMSNorm for the regular Gemma 3 shapes."""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


_EPS = 1e-6


def _norm_kernel(x_ref, weight_ref, out_ref):
    x = x_ref[...].astype(jnp.float32)
    weight = weight_ref[...].astype(jnp.float32)
    hidden = x.shape[-1]
    inv_rms = jax.lax.rsqrt(jnp.sum(x * x, axis=-1, keepdims=True) * (1.0 / hidden) + _EPS)
    out_ref[...] = (x * inv_rms * (1.0 + weight)).astype(jnp.bfloat16)


def _pallas_norm(x, weight, rows_per_block):
    rows, hidden = x.shape
    x_spec = pl.BlockSpec((rows_per_block, hidden), lambda i: (i, 0))
    w_spec = pl.BlockSpec((hidden,), lambda i: 0)
    return pl.pallas_call(
        _norm_kernel,
        grid=(rows // rows_per_block,),
        in_specs=(x_spec, w_spec),
        out_specs=x_spec,
        out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
        interpret=None if jax.default_backend() == "tpu" else pltpu.InterpretParams(),
    )(x, weight)


def run(x, weight):
    rows, hidden = x.shape
    if hidden == 5376 and rows != 64 and rows % 64 == 0:
        return _pallas_norm(x, weight, 64)
    if hidden == 128 and rows % 1024 == 0:
        return _pallas_norm(x, weight, 1024)
    xf = x.astype(jnp.float32)
    normed = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + _EPS)
    return (normed * (1.0 + weight.astype(jnp.float32))).astype(jnp.bfloat16)

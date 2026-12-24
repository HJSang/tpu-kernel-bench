"""Fused residual add and Llama RMS normalization."""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_EPS = 1e-5
_ROWS_PER_PROGRAM = 8


def _kernel(residual_ref, x_ref, weight_ref, out_ref, h_ref):
    h = (residual_ref[...] + x_ref[...]).astype(jnp.bfloat16)
    h_ref[...] = h
    hf = h.astype(jnp.float32)
    inv_rms = jax.lax.rsqrt(jnp.mean(hf * hf, axis=-1, keepdims=True) + _EPS)
    normed = (hf * inv_rms).astype(jnp.bfloat16)
    out_ref[...] = weight_ref[...] * normed


def _pallas_run(residual, x, weight):
    rows, hidden = residual.shape
    block = (_ROWS_PER_PROGRAM, hidden)

    def index_map(row):
        return row, 0

    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        _kernel,
        out_shape=(jax.ShapeDtypeStruct(residual.shape, residual.dtype),
                   jax.ShapeDtypeStruct(residual.shape, residual.dtype)),
        grid=(rows // _ROWS_PER_PROGRAM,),
        in_specs=(
            pl.BlockSpec(block, index_map),
            pl.BlockSpec(block, index_map),
            pl.BlockSpec((hidden,), lambda row: 0),
        ),
        out_specs=(pl.BlockSpec(block, index_map), pl.BlockSpec(block, index_map)),
        compiler_params=pltpu.CompilerParams(disable_bounds_checks=True),
        **kwargs,
    )(residual, x, weight)


def run(residual, x, weight):
    rows, hidden = residual.shape
    if hidden == 4096 and rows % _ROWS_PER_PROGRAM == 0:
        return _pallas_run(residual, x, weight)
    h = (residual + x).astype(jnp.bfloat16)
    hf = h.astype(jnp.float32)
    normed = hf * jax.lax.rsqrt(jnp.mean(hf * hf, axis=-1, keepdims=True) + _EPS)
    return weight * normed.astype(jnp.bfloat16), h

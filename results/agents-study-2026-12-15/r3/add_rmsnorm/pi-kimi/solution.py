import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-5


def _kernel(residual_ref, x_ref, weight_ref, out_ref, h_ref):
    h = (residual_ref[...] + x_ref[...]).astype(jnp.bfloat16)
    h_ref[...] = h
    hf = h.astype(jnp.float32)
    mean = jnp.sum(hf * hf, axis=-1, keepdims=True) * (1.0 / h.shape[-1])
    scale = jax.lax.rsqrt(mean + EPS)
    normed = (hf * scale).astype(jnp.bfloat16)
    out_ref[...] = normed * weight_ref[...]


def _fused(residual, x, weight):
    rows, hidden = residual.shape
    block = (8, hidden)
    grid = (rows // 8,)
    return pl.pallas_call(
        _kernel,
        grid=grid,
        in_specs=[
            pl.BlockSpec(block, lambda i: (i, 0)),
            pl.BlockSpec(block, lambda i: (i, 0)),
            pl.BlockSpec((hidden,), lambda i: 0),
        ],
        out_specs=[
            pl.BlockSpec(block, lambda i: (i, 0)),
            pl.BlockSpec(block, lambda i: (i, 0)),
        ],
        out_shape=[jax.ShapeDtypeStruct(residual.shape, residual.dtype),
                   jax.ShapeDtypeStruct(residual.shape, residual.dtype)],
        compiler_params=pltpu.CompilerParams(),
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else None,
    )(residual, x, weight)


def run(residual, x, weight):
    if residual.shape[-1] % 128 == 0 and residual.shape[0] % 8 == 0:
        return _fused(residual, x, weight)
    h = (residual + x).astype(jnp.bfloat16)
    hf = h.astype(jnp.float32)
    normed = hf * jax.lax.rsqrt(jnp.mean(hf * hf, axis=-1, keepdims=True) + EPS)
    return weight * normed.astype(jnp.bfloat16), h

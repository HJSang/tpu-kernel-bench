"""Fused Pallas RMSNorm forward and backward for TPU."""
import functools
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6


def _kernel(x_ref, weight_ref, dy_ref, y_ref, dx_ref, dw_ref, *, rows):
    if rows % x_ref.shape[0]:
        rows_here = pl.program_id(0) * x_ref.shape[0] + jnp.arange(x_ref.shape[0])
        mask = (rows_here < rows)[:, None]
        x = jnp.where(mask, x_ref[...], 0).astype(jnp.float32)
        dy = jnp.where(mask, dy_ref[...], 0).astype(jnp.float32)
    else:
        x = x_ref[...].astype(jnp.float32)
        dy = dy_ref[...].astype(jnp.float32)
    weight = weight_ref[...].astype(jnp.float32)
    hidden = x.shape[1]

    rstd = jax.lax.rsqrt(jnp.sum(x * x, axis=1, keepdims=True) / hidden + EPS)
    normed = x * rstd
    y_ref[...] = weight_ref[...] * normed.astype(jnp.bfloat16)

    g = dy * weight
    dot = jnp.sum(g * x, axis=1, keepdims=True)
    dx = rstd * (g - x * (rstd * rstd * dot / hidden))
    dx_ref[...] = dx.astype(jnp.bfloat16)
    dw = jnp.sum(dy * normed, axis=0)
    dw_ref[...] = jnp.pad(dw, (0, dw_ref.shape[0] - hidden))


def run(x, weight, dy):
    rows, hidden = x.shape
    block_rows = 128
    blocks = (rows + block_rows - 1) // block_rows
    interpret = pltpu.InterpretParams() if jax.default_backend() != "tpu" else False

    def spec(index):
        return pl.BlockSpec((block_rows, hidden), lambda i: (index(i), 0))

    y, dx, partial = pl.pallas_call(
        functools.partial(_kernel, rows=rows),
        out_shape=(
            jax.ShapeDtypeStruct(x.shape, x.dtype),
            jax.ShapeDtypeStruct(x.shape, x.dtype),
            jax.ShapeDtypeStruct((blocks * 4096,), jnp.float32),
        ),
        grid=(blocks,),
        in_specs=(
            spec(lambda i: i),
            pl.BlockSpec((hidden,), lambda i: (0,)),
            spec(lambda i: i),
        ),
        out_specs=(
            spec(lambda i: i),
            spec(lambda i: i),
            pl.BlockSpec((4096,), lambda i: (i,)),
        ),
        interpret=interpret,
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=64 * 1024 * 1024),
        name="rmsnorm_fwd_bwd",
    )(x, weight, dy)
    dweight = jnp.sum(partial.reshape(blocks, 4096), axis=0)[:hidden]
    return y, dx, dweight

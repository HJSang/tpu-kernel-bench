import jax
import jax.numpy as jnp
import functools
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6


def _kernel(x_ref, weight_ref, dy_ref, y_ref, dx_ref, dw_ref, rows):
    x = x_ref[...].astype(jnp.float32)
    dy = dy_ref[...].astype(jnp.float32)
    if rows % x.shape[0]:
        valid = (pl.program_id(0) * x.shape[0] + jnp.arange(x.shape[0])) < rows
        x = jnp.where(valid[:, None], x, 0.0)
        dy = jnp.where(valid[:, None], dy, 0.0)
    weight = weight_ref[...].astype(jnp.float32)

    rstd = jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + EPS)
    normed = x * rstd
    y_ref[...] = (weight * normed.astype(jnp.bfloat16)).astype(jnp.bfloat16)

    g = dy * weight
    dot = jnp.sum(g * x, axis=-1, keepdims=True)
    dx = rstd * (g - x * (rstd * rstd * dot / x.shape[-1]))
    dx_ref[...] = dx.astype(jnp.bfloat16)
    dw = jnp.sum(dy * normed, axis=0)
    dw_ref[...] = jnp.concatenate((dw, jnp.zeros((dw_ref.shape[0] - dw.shape[0],), dw.dtype)))


def run(x, weight, dy):
    rows, hidden = x.shape
    block_rows = 8 if rows < 128 else 128
    blocks = (rows + block_rows - 1) // block_rows
    partial_hidden = ((hidden + 1023) // 1024) * 1024

    def row_index(i):
        return (i, 0)

    y, dx, partial = pl.pallas_call(
        functools.partial(_kernel, rows=rows),
        out_shape=(
            jax.ShapeDtypeStruct(x.shape, x.dtype),
            jax.ShapeDtypeStruct(x.shape, x.dtype),
            jax.ShapeDtypeStruct((blocks * partial_hidden,), jnp.float32),
        ),
        grid=(blocks,),
        in_specs=(
            pl.BlockSpec((block_rows, hidden), row_index, pipeline_mode=pl.Buffered(2)),
            pl.BlockSpec((hidden,), lambda i: (0,), pipeline_mode=pl.Buffered(2)),
            pl.BlockSpec((block_rows, hidden), row_index, pipeline_mode=pl.Buffered(2)),
        ),
        out_specs=(
            pl.BlockSpec((block_rows, hidden), row_index, pipeline_mode=pl.Buffered(2)),
            pl.BlockSpec((block_rows, hidden), row_index, pipeline_mode=pl.Buffered(2)),
            pl.BlockSpec((partial_hidden,), lambda i: (i,), pipeline_mode=pl.Buffered(2)),
        ),
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else False,
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=64 * 1024 * 1024),
        name="rmsnorm_fwd_bwd",
    )(x, weight, dy)
    return y, dx, jnp.sum(partial.reshape(blocks, partial_hidden), axis=0)[:hidden]

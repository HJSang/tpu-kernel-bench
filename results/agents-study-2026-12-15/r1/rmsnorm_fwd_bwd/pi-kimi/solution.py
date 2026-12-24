import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6


def _rmsnorm_kernel(x_ref, weight_ref, dy_ref, y_ref, dx_ref, dw_ref):
    x = x_ref[...].astype(jnp.float32)
    dy = dy_ref[...].astype(jnp.float32)
    weight = weight_ref[...]
    wf = weight.astype(jnp.float32)[None, :]

    rstd = jax.lax.rsqrt(jnp.mean(x * x, axis=1, keepdims=True) + EPS)
    normed = x * rstd
    y_ref[...] = weight[None, :] * normed.astype(jnp.bfloat16)

    g = dy * wf
    dot = jnp.sum(g * x, axis=1, keepdims=True)
    dx = rstd * g - x * ((rstd * rstd * rstd) * (1.0 / x.shape[1])) * dot
    dx_ref[...] = dx.astype(jnp.bfloat16)
    dw_ref[...] = jnp.sum(dy * normed, axis=0, keepdims=True)[None, :, :]


def _run_blocked(x, weight, dy, block_rows):
    rows, hidden = x.shape
    blocks = (rows + block_rows - 1) // block_rows

    def row_spec(index):
        return pl.BlockSpec((block_rows, hidden), lambda i: (i, 0))

    partials = pl.pallas_call(
        _rmsnorm_kernel,
        grid=(blocks,),
        in_specs=[
            row_spec(0),
            pl.BlockSpec((hidden,), lambda i: (0,)),
            row_spec(0),
        ],
        out_specs=[
            row_spec(0),
            row_spec(0),
            pl.BlockSpec((1, 1, hidden), lambda i: (i, 0, 0)),
        ],
        out_shape=(
            jax.ShapeDtypeStruct(x.shape, x.dtype),
            jax.ShapeDtypeStruct(x.shape, x.dtype),
            jax.ShapeDtypeStruct((blocks, 1, hidden), jnp.float32),
        ),
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else None,
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=32 * 1024 * 1024),
    )(x, weight, dy)
    y, dx, dw_partials = partials
    return y, dx, jnp.sum(dw_partials, axis=(0, 1), dtype=jnp.float32)


def run(x, weight, dy):
    block_rows = 16
    if x.shape[0] % block_rows:
        xf = x.astype(jnp.float32)
        rstd = jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
        normed = xf * rstd
        y = weight * normed.astype(jnp.bfloat16)
        g = dy.astype(jnp.float32) * weight
        dx = rstd * g - xf * (rstd ** 3 / x.shape[-1]) * jnp.sum(
            g * xf, axis=-1, keepdims=True)
        dweight = jnp.sum(dy.astype(jnp.float32) * normed, axis=0)
        return y, dx.astype(jnp.bfloat16), dweight
    return _run_blocked(x, weight, dy, block_rows)

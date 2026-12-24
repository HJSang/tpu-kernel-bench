"""RMSNorm (eps 1e-6): Pallas TPU kernel for narrow-hidden shapes, XLA elsewhere."""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6

# hidden -> rows per block (input block ~1 MiB for 128, ~512 KiB for 512)
_BLOCK_ROWS = {128: 4096, 512: 512}


def _xla(x, weight):
    xf = x.astype(jnp.float32)
    normed = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return weight * normed.astype(jnp.bfloat16)


def _kernel(x_ref, w_ref, o_ref, *, inv_h):
    xf = x_ref[...].astype(jnp.float32)
    ms = jnp.sum(xf * xf, axis=-1, keepdims=True) * inv_h
    normed = (xf * jax.lax.rsqrt(ms + EPS)).astype(jnp.bfloat16)
    w = w_ref[...].astype(jnp.float32)
    o_ref[...] = (w * normed.astype(jnp.float32)).astype(o_ref.dtype)


def _pallas(x, weight, br):
    rows, h = x.shape
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        functools.partial(_kernel, inv_h=1.0 / h),
        out_shape=jax.ShapeDtypeStruct((rows, h), x.dtype),
        grid=(rows // br,),
        in_specs=[pl.BlockSpec((br, h), lambda i: (i, 0)),
                  pl.BlockSpec((1, h), lambda i: (0, 0))],
        out_specs=pl.BlockSpec((br, h), lambda i: (i, 0)),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        **kwargs,
    )(x, weight.reshape(1, h))


def run(x, weight):
    rows, h = x.shape
    br = _BLOCK_ROWS.get(h)
    if br is not None and x.dtype == jnp.bfloat16:
        br = min(br, rows)
        if rows % br == 0 and br % 16 == 0:
            return _pallas(x, weight, br)
    return _xla(x, weight)

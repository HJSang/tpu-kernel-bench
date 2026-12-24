import functools
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6


def _kernel(x_ref, w_ref, o_ref):
    xf = x_ref[...].astype(jnp.float32)
    ms = jnp.mean(xf * xf, axis=-1, keepdims=True)
    r = jax.lax.rsqrt(ms + EPS)
    w1 = 1.0 + w_ref[...].astype(jnp.float32)
    o_ref[...] = ((xf * r) * w1).astype(o_ref.dtype)


def _pick_block(rows):
    if rows >= 2048:
        return 256
    if rows >= 64 and rows % 32 == 0:
        return 32
    return rows


def run(x, weight):
    rows, h = x.shape
    br = _pick_block(rows)
    w2 = weight.reshape(1, h)
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        _kernel,
        out_shape=jax.ShapeDtypeStruct((rows, h), x.dtype),
        grid=(pl.cdiv(rows, br),),
        in_specs=[
            pl.BlockSpec((br, h), lambda i: (i, 0)),
            pl.BlockSpec((1, h), lambda i: (0, 0)),
        ],
        out_specs=pl.BlockSpec((br, h), lambda i: (i, 0)),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=48 * 1024 * 1024,
        ),
        **kwargs,
    )(x, w2)

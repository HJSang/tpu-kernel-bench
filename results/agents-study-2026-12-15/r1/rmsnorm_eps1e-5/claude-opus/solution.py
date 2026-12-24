"""RMSNorm (HF LlamaRMSNorm, eps 1e-5): Pallas TPU kernel for large aligned inputs, XLA otherwise."""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-5


def _xla(x, weight):
    xf = x.astype(jnp.float32)
    normed = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return weight * normed.astype(jnp.bfloat16)


def _kernel(x_ref, w_ref, o_ref, *, inv_h):
    xf = x_ref[...].astype(jnp.float32)
    ms = jnp.sum(xf * xf, axis=-1, keepdims=True) * inv_h
    r = jax.lax.rsqrt(ms + EPS)
    xf = x_ref[...].astype(jnp.float32)
    normed = (xf * r).astype(jnp.bfloat16).astype(jnp.float32)
    # bf16*bf16 is exact in f32, so rounding once equals a bf16 multiply.
    o_ref[...] = (normed * w_ref[...].astype(jnp.float32)).astype(o_ref.dtype)


def _pallas(x, weight, block_rows):
    rows, hidden = x.shape
    w2 = weight.reshape(1, hidden)
    kw = {}
    if jax.default_backend() != "tpu":
        kw["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        functools.partial(_kernel, inv_h=1.0 / hidden),
        out_shape=jax.ShapeDtypeStruct((rows, hidden), x.dtype),
        grid=(pl.cdiv(rows, block_rows),),
        in_specs=[
            pl.BlockSpec((block_rows, hidden), lambda i: (i, 0)),
            pl.BlockSpec((1, hidden), lambda i: (0, 0)),
        ],
        out_specs=pl.BlockSpec((block_rows, hidden), lambda i: (i, 0)),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=48 * 1024 * 1024,
        ),
        **kw,
    )(x, w2)


def run(x, weight):
    rows, hidden = x.shape
    if hidden % 128 == 0 and rows % 8 == 0 and rows * hidden >= 1024 * 4096:
        block_rows = max(8, min(rows, (256 * 4096) // hidden) // 8 * 8)
        return _pallas(x, weight, block_rows)
    return _xla(x, weight)

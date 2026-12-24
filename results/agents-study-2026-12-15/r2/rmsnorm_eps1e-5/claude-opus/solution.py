"""RMSNorm (HF LlamaRMSNorm, eps 1e-5): Pallas TPU kernel for large row counts, XLA otherwise."""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-5
BLOCK_ROWS = 256   # 256 x 4096 bf16 = 2 MiB per block
SUB_ROWS = 16      # inner chunk: one packed bf16 sublane tile


def _xla(x, weight):
    xf = x.astype(jnp.float32)
    normed = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return weight * normed.astype(jnp.bfloat16)


def _kernel(x_ref, w_ref, o_ref, *, hidden, block_rows, sub_rows):
    w = w_ref[...].astype(jnp.float32)  # (1, hidden)
    inv_h = 1.0 / hidden

    def body(i, carry):
        r = pl.multiple_of(i * sub_rows, sub_rows)
        xf = x_ref[pl.ds(r, sub_rows), :].astype(jnp.float32)
        ms = jnp.sum(xf * xf, axis=-1, keepdims=True) * inv_h
        inv = jax.lax.rsqrt(ms + EPS)
        normed = (xf * inv).astype(jnp.bfloat16).astype(jnp.float32)
        # bf16*bf16 is exact in f32, so rounding once gives the bf16 product.
        o_ref[pl.ds(r, sub_rows), :] = (normed * w).astype(o_ref.dtype)
        return carry

    jax.lax.fori_loop(0, block_rows // sub_rows, body, 0, unroll=2)


def _pallas(x, weight):
    rows, hidden = x.shape
    br = BLOCK_ROWS
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        functools.partial(_kernel, hidden=hidden, block_rows=br, sub_rows=SUB_ROWS),
        out_shape=jax.ShapeDtypeStruct((rows, hidden), x.dtype),
        grid=(rows // br,),
        in_specs=[pl.BlockSpec((br, hidden), lambda i: (i, 0)),
                  pl.BlockSpec((1, hidden), lambda i: (0, 0))],
        out_specs=pl.BlockSpec((br, hidden), lambda i: (i, 0)),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",),
                                             vmem_limit_bytes=32 * 1024 * 1024),
        **kwargs,
    )(x, weight.reshape(1, hidden))


def run(x, weight):
    rows, hidden = x.shape
    if (x.dtype == jnp.bfloat16 and weight.dtype == jnp.bfloat16 and hidden % 128 == 0
            and rows % BLOCK_ROWS == 0 and rows // BLOCK_ROWS >= 8):
        return _pallas(x, weight)
    return _xla(x, weight)

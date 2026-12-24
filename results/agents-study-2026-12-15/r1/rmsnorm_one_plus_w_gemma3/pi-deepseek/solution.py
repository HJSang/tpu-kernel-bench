"""Gemma3 RMSNorm (1 + weight): Pallas TPU kernel with a pipelined DMA loop."""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6


def _make_body(inv_h, block, hidden):
    def _body(x_ref, w_ref, o_ref):
        x = x_ref[...].astype(jnp.float32)
        ss = jnp.sum(x * x, axis=-1)
        rstd = jax.lax.rsqrt(ss * inv_h + EPS)
        w1 = 1.0 + w_ref[...].astype(jnp.float32)
        o_ref[...] = ((x * rstd[:, None]) * w1[None, :]).astype(jnp.bfloat16)
    return _body


def _pallas(x, weight, block, nbuffers):
    rows, hidden = x.shape
    nblocks = rows // block

    def kernel(x_ref, w_ref, o_ref):
        def body(xb, wb, ob):
            x = xb[...].astype(jnp.float32)
            ss = jnp.sum(x * x, axis=-1)
            rstd = jax.lax.rsqrt(ss * (1.0 / hidden) + EPS)
            w1 = 1.0 + wb[...].astype(jnp.float32)
            ob[...] = ((x * rstd[:, None]) * w1[None, :]).astype(jnp.bfloat16)

        pltpu.emit_pipeline(
            body,
            grid=(nblocks,),
            in_specs=[
                pl.BlockSpec((block, hidden), lambda i: (i, 0),
                             pipeline_mode=pl.Buffered(buffer_count=nbuffers)),
                pl.BlockSpec((hidden,), lambda i: (0,)),
            ],
            out_specs=pl.BlockSpec((block, hidden), lambda i: (i, 0)),
        )(x_ref, w_ref, o_ref)

    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((rows, hidden), jnp.bfloat16),
        grid=(1,),
        in_specs=[pl.BlockSpec(memory_space=pltpu.HBM),
                  pl.BlockSpec(memory_space=pltpu.HBM)],
        out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
    )(x, weight)


def _plain(x, weight):
    xf = x.astype(jnp.float32)
    normed = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return (normed * (1.0 + weight.astype(jnp.float32))).astype(jnp.bfloat16)


def run(x, weight):
    rows, hidden = x.shape
    if hidden % 128 or rows % 8 or rows * hidden < 2_000_000:
        return _plain(x, weight)
    block = 128
    while rows % block:
        block //= 2
    return _pallas(x, weight, block, 2)

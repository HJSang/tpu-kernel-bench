"""Zero-centered RMSNorm (Qwen3.5) as a row-tiled Pallas TPU kernel."""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6


def _norm(x, w1):
    xf = x.astype(jnp.float32)
    ms = jnp.mean(xf * xf, axis=-1, keepdims=True)
    return ((xf * jax.lax.rsqrt(ms + EPS)) * w1).astype(jnp.bfloat16)


def _kernel(x_ref, w_ref, o_ref, *, sub):
    w1 = 1.0 + w_ref[...].astype(jnp.float32)
    br = x_ref.shape[0]
    if sub is None:
        o_ref[...] = _norm(x_ref[...], w1).astype(o_ref.dtype)
        return

    def body(j, carry):
        r = pl.multiple_of(j * sub, sub)
        o_ref[pl.ds(r, sub), :] = _norm(x_ref[pl.ds(r, sub), :], w1).astype(o_ref.dtype)
        return carry

    jax.lax.fori_loop(0, br // sub, body, 0, unroll=2)


def _pick_block(rows):
    """(block rows, in-kernel sub-chunk rows or None)."""
    if rows >= 4096 and rows % 512 == 0:
        return 512, 32
    if rows >= 1024 and rows % 256 == 0:
        return 256, 32
    if rows >= 64 and rows % 32 == 0 and rows <= 256:
        return 32, None
    if rows <= 256:
        return rows, None
    return 256, 32


def run(x, weight):
    rows, d = x.shape
    br, sub = _pick_block(rows)
    grid = (pl.cdiv(rows, br),)
    w2 = weight.reshape(1, d)
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        functools.partial(_kernel, sub=sub),
        out_shape=jax.ShapeDtypeStruct((rows, d), x.dtype),
        grid=grid,
        in_specs=[
            pl.BlockSpec((br, d), lambda i: (i, 0)),
            pl.BlockSpec((1, d), lambda i: (0, 0)),
        ],
        out_specs=pl.BlockSpec((br, d), lambda i: (i, 0)),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=48 * 1024 * 1024,
        ),
        **kwargs,
    )(x, w2)

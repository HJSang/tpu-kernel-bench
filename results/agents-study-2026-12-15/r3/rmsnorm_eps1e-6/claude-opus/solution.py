"""RMSNorm (eps 1e-6) as a row-tiled Pallas TPU kernel.

f32 statistics, normalized row rounded to bf16, then multiplied by the bf16 weight (bf16 result).
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6


def _baseline(x, weight):
    xf = x.astype(jnp.float32)
    normed = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return weight * normed.astype(jnp.bfloat16)


def _kernel(x_ref, w_ref, o_ref, *, chunk, n_chunks, hidden, use_mxu):
    w = w_ref[...]  # (1, hidden) bf16
    inv_h = 1.0 / hidden
    if use_mxu:
        ones = jnp.ones((hidden, 128), jnp.bfloat16)

    def body(i, carry):
        r = pl.multiple_of(i * chunk, chunk)
        xf = x_ref[pl.ds(r, chunk), :].astype(jnp.float32)
        x2 = xf * xf
        if use_mxu:
            # Row sums on the MXU, broadcast across all 128 lanes.  x2 = hi + lo split in bf16 keeps
            # ~f32 accuracy (products are exact, accumulation in f32).
            hi = x2.astype(jnp.bfloat16)
            lo = (x2 - hi.astype(jnp.float32)).astype(jnp.bfloat16)
            s = (jnp.dot(hi, ones, preferred_element_type=jnp.float32)
                 + jnp.dot(lo, ones, preferred_element_type=jnp.float32))
            if hidden != 128:
                s = s[:, :1]
        else:
            s = jnp.sum(x2, axis=-1, keepdims=True)
        inv = jax.lax.rsqrt(s * inv_h + EPS)
        # Reload x rather than keeping the f32 copy live (avoids vreg spills on wide rows).
        xf2 = x_ref[pl.ds(r, chunk), :].astype(jnp.float32)
        normed = (xf2 * inv).astype(jnp.bfloat16)
        o_ref[pl.ds(r, chunk), :] = normed * w
        return carry

    jax.lax.fori_loop(0, n_chunks, body, 0, unroll=min(n_chunks, 2))


def _pick(rows, hidden):
    chunk = max(16, 32768 // hidden)
    target = {128: 4096, 512: 512}.get(hidden, max(chunk, (2 << 20) // (hidden * 2)))
    # round target down to a power-of-two multiple of chunk that divides rows
    blk = chunk
    while blk * 2 <= target and rows % (blk * 2) == 0:
        blk *= 2
    if rows % blk:
        return None
    return chunk, blk


def run(x, weight):
    rows, hidden = x.shape
    if hidden % 128 or rows * hidden < (1 << 20) or x.dtype != jnp.bfloat16:
        return _baseline(x, weight)
    picked = _pick(rows, hidden)
    if picked is None:
        return _baseline(x, weight)
    chunk, blk = picked
    kern = functools.partial(_kernel, chunk=chunk, n_chunks=blk // chunk, hidden=hidden,
                             use_mxu=hidden <= 128)
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        kern,
        grid=(rows // blk,),
        in_specs=[pl.BlockSpec((blk, hidden), lambda i: (i, 0)),
                  pl.BlockSpec((1, hidden), lambda i: (0, 0))],
        out_specs=pl.BlockSpec((blk, hidden), lambda i: (i, 0)),
        out_shape=jax.ShapeDtypeStruct((rows, hidden), jnp.bfloat16),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",),
                                             vmem_limit_bytes=48 << 20),
        **kwargs,
    )(x, weight.reshape(1, hidden))

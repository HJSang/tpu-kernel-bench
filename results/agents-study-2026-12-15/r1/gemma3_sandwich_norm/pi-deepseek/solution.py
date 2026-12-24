"""Fused Gemma3 post-attention sandwich norm.

`post = rmsnorm(attn_out, w_post)`, `h = bf16(residual + post)`, `x_ffn = rmsnorm(h, w_pre)`
is one Pallas TPU kernel: the row is never re-read from HBM and `h` is consumed from VMEM
for the second norm, so the kernel moves 4 arrays (2 in, 2 out) instead of the 6 a plain
XLA schedule needs.  Every program owns R rows of the full hidden size, which makes the
tile DMA-contiguous; the grid is pipelined by XLA with double-buffered windows so the
next tile's loads overlap this tile's math and the previous tile's stores.
"""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6


def _rmsnorm(x, weight):
    xf = x.astype(jnp.float32)
    return (
        xf
        * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
        * (1.0 + weight.astype(jnp.float32))
    ).astype(jnp.bfloat16)


def _plain(attn_out, residual, w1, w2):
    h = residual + _rmsnorm(attn_out, w1)
    return h, _rmsnorm(h, w2)


def _kernel(a_ref, r_ref, w1_ref, w2_ref, h_ref, o_ref, *, inv_h, eps):
    # rmsnorm(attn_out, w1) -> residual add -> rmsnorm(h, w2), all in VMEM.
    af = a_ref[...].astype(jnp.float32)
    inv = jax.lax.rsqrt(jnp.sum(af * af, axis=1, keepdims=True) * inv_h + eps)
    xf = r_ref[...].astype(jnp.float32)
    w1 = 1.0 + w1_ref[...].astype(jnp.float32)
    hq = (xf + af * (inv * w1)).astype(jnp.bfloat16)
    h_ref[...] = hq
    hf = hq.astype(jnp.float32)
    inv2 = jax.lax.rsqrt(jnp.sum(hf * hf, axis=1, keepdims=True) * inv_h + eps)
    w2 = 1.0 + w2_ref[...].astype(jnp.float32)
    o_ref[...] = (hf * (inv2 * w2)).astype(jnp.bfloat16)


def _rows_per_block(tokens):
    R = 64 if tokens >= 512 else 32
    while tokens % R:
        R //= 2
    return R


def _fused(attn_out, residual, w1, w2):
    tokens, hidden = attn_out.shape
    R = _rows_per_block(tokens)
    nblk = tokens // R
    bf = jnp.bfloat16
    in_blk = pl.BlockSpec((R, hidden), lambda i: (i, 0), pipeline_mode=pl.Buffered(2))
    w_blk = pl.BlockSpec((hidden,), lambda i: (0,))
    out_blk = pl.BlockSpec((R, hidden), lambda i: (i, 0), pipeline_mode=pl.Buffered(2))
    kwargs = {"in_specs": (in_blk, in_blk, w_blk, w_blk), "out_specs": (out_blk, out_blk)}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        lambda a, r, p, q, h, o: _kernel(
            a, r, p, q, h, o, inv_h=1.0 / float(hidden), eps=EPS
        ),
        out_shape=(
            jax.ShapeDtypeStruct((tokens, hidden), bf),
            jax.ShapeDtypeStruct((tokens, hidden), bf),
        ),
        grid=(nblk,),
        **kwargs,
    )(attn_out, residual, w1, w2)


def run(attn_out, residual, post_attention_weight, pre_feedforward_weight):
    tokens, hidden = attn_out.shape
    if tokens % 8 or tokens < 8 or hidden % 128:
        return _plain(attn_out, residual, post_attention_weight, pre_feedforward_weight)
    return _fused(attn_out, residual, post_attention_weight, pre_feedforward_weight)

"""Fused post-attention residual and pre-FFN RMSNorm for Gemma 3."""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _rmsnorm(x, scale):
    x = x.astype(jnp.float32)
    hidden = x.shape[1]
    # Accumulate squares across 21 pairs of 128-lane tiles, then do
    # just one horizontal reduction per row. All partials stay in fp32.
    width = 256 if hidden % 256 == 0 else 128
    part = x[:, :width]
    squares = part * part
    for start in range(width, hidden, width):
        part = x[:, start:start + width]
        squares = squares + part * part
    ss = jnp.sum(squares, axis=1, keepdims=True)
    inv_rms = jax.lax.rsqrt(ss * (1.0 / hidden) + 1e-6)
    return (x * inv_rms * scale).astype(jnp.bfloat16)


def _kernel(attn, residual, post_weight, ffn_weight, h, x_ffn):
    post_scale = (1.0 + post_weight[...].astype(jnp.float32)).reshape(1, -1)
    ffn_scale = (1.0 + ffn_weight[...].astype(jnp.float32)).reshape(1, -1)
    rows = min(64, attn.shape[0])

    def process(i, _):
        tile = pl.ds(i * rows, rows)
        post = _rmsnorm(attn[tile, :], post_scale)
        # Both operands and the sum are bf16. Normalize this rounded sum.
        updated = residual[tile, :] + post
        h[tile, :] = updated
        x_ffn[tile, :] = _rmsnorm(updated, ffn_scale)

    if rows == attn.shape[0]:
        process(0, None)
    else:
        jax.lax.fori_loop(0, attn.shape[0] // rows, process, None)


def run(attn_out, residual, post_attention_weight, pre_feedforward_weight):
    tokens, hidden = attn_out.shape
    # Double-buffer 256 rows in prefill, with four 64-row compute steps.
    # Decode fits in a single step.
    block = 256 if tokens % 256 == 0 else min(tokens, 64)
    data = pl.BlockSpec((block, hidden), lambda i: (i, 0))
    weight = pl.BlockSpec((hidden // 128, 128), lambda i: (0, 0))
    output = jax.ShapeDtypeStruct(attn_out.shape, attn_out.dtype)
    call = pl.pallas_call(
        _kernel,
        out_shape=(output, output),
        grid=(pl.cdiv(tokens, block),),
        in_specs=[data, data, weight, weight],
        out_specs=(data, data),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else False,
    )
    # The 128-wide weight view is a bitcast in TPU memory. Let the
    # kernel pipeline issue all input transfers directly from HBM.
    inputs = (
        attn_out,
        residual,
        post_attention_weight.reshape(-1, 128),
        pre_feedforward_weight.reshape(-1, 128),
    )
    return call(*(pltpu.with_memory_space_constraint(x, pltpu.HBM) for x in inputs))

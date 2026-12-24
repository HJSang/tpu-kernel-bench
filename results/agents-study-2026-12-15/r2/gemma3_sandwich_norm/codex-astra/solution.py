"""Gemma 3 sandwich normalization on full-width TPU tiles."""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _rmsnorm(x, weight):
    x = x.astype(jnp.float32)
    sum_sq = jnp.sum(x * x, axis=-1, keepdims=True)
    inv_rms = jax.lax.rsqrt(sum_sq * (1.0 / x.shape[-1]) + 1e-6)
    scale = 1.0 + weight.astype(jnp.float32)
    return (x * inv_rms * scale).astype(jnp.bfloat16)


def _sandwich(a_ref, residual_ref, post_w_ref, ffn_w_ref, h_ref, ffn_ref):
    post = _rmsnorm(a_ref[...], post_w_ref[...])
    # Both the add and its result are bf16. Reuse that rounded value locally.
    h = residual_ref[...] + post
    h_ref[...] = h
    ffn_ref[...] = _rmsnorm(h, ffn_w_ref[...])


def run(attn_out, residual, post_attention_weight, pre_feedforward_weight):
    tokens, width = attn_out.shape
    rows = min(tokens, 128)
    tile = pl.BlockSpec((rows, width), lambda i: (i, 0))
    weight = pl.BlockSpec()
    output = jax.ShapeDtypeStruct(attn_out.shape, jnp.bfloat16)

    # Keep activation transfers in the kernel's pipeline, even when the
    # entire decode batch could be prefetched into VMEM by XLA.
    on_tpu = jax.default_backend() == "tpu"
    if on_tpu:
        attn_out = pltpu.with_memory_space_constraint(attn_out, pltpu.HBM)
        residual = pltpu.with_memory_space_constraint(residual, pltpu.HBM)

    return pl.pallas_call(
        _sandwich,
        grid=(pl.cdiv(tokens, rows),),
        in_specs=(tile, tile, weight, weight),
        out_specs=(tile, tile),
        out_shape=(output, output),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            allow_input_fusion=(False, False, True, True),
        ),
        interpret=False if on_tpu else pltpu.InterpretParams(),
    )(
        attn_out,
        residual,
        post_attention_weight[None, :],
        pre_feedforward_weight[None, :],
    )

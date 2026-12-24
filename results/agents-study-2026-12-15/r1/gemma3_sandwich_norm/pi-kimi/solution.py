"""Fused Gemma3 post-attention RMSNorm, residual, and pre-FFN RMSNorm."""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6


def _reference(attn_out, residual, post_attention_weight, pre_feedforward_weight):
    def rmsnorm(x, weight):
        xf = x.astype(jnp.float32)
        scale = jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
        return (xf * scale * (1.0 + weight.astype(jnp.float32))).astype(jnp.bfloat16)

    h = residual + rmsnorm(attn_out, post_attention_weight)
    return h, rmsnorm(h, pre_feedforward_weight)


def _kernel(attn_ref, residual_ref, post_w_ref, pre_w_ref, h_ref, ffn_ref):
    attn = attn_ref[...].astype(jnp.float32)
    scale = jax.lax.rsqrt(jnp.sum(attn * attn, axis=1, keepdims=True) * (1.0 / 5376.0) + EPS)
    post = (attn * scale * (1.0 + post_w_ref[...].astype(jnp.float32))).astype(jnp.bfloat16)
    h = (residual_ref[...].astype(jnp.float32) + post.astype(jnp.float32)).astype(jnp.bfloat16)
    h_ref[...] = h

    hf = h.astype(jnp.float32)
    scale = jax.lax.rsqrt(jnp.sum(hf * hf, axis=1, keepdims=True) * (1.0 / 5376.0) + EPS)
    ffn_ref[...] = (hf * scale * (1.0 + pre_w_ref[...].astype(jnp.float32))).astype(jnp.bfloat16)


def _fused(attn_out, residual, post_attention_weight, pre_feedforward_weight, rows):
    tokens, hidden = attn_out.shape
    block = (rows, hidden)

    def row_index(i):
        return (i, 0)

    def weight_index(i):
        return (0,)

    in_specs = [
        pl.BlockSpec(block, row_index),
        pl.BlockSpec(block, row_index),
        pl.BlockSpec((hidden,), weight_index),
        pl.BlockSpec((hidden,), weight_index),
    ]
    out_specs = [pl.BlockSpec(block, row_index), pl.BlockSpec(block, row_index)]
    params = {}
    if jax.default_backend() != "tpu":
        params["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        _kernel,
        grid=(tokens // rows,),
        in_specs=in_specs,
        out_specs=out_specs,
        out_shape=[jax.ShapeDtypeStruct(attn_out.shape, attn_out.dtype),
                   jax.ShapeDtypeStruct(attn_out.shape, attn_out.dtype)],
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=64 * 1024 * 1024),
        **params,
    )(attn_out, residual, post_attention_weight, pre_feedforward_weight)


def run(attn_out, residual, post_attention_weight, pre_feedforward_weight):
    if attn_out.shape[1] != 5376:
        return _reference(attn_out, residual, post_attention_weight, pre_feedforward_weight)
    rows = 8 if attn_out.shape[0] == 64 else 16
    return _fused(attn_out, residual, post_attention_weight, pre_feedforward_weight, rows)

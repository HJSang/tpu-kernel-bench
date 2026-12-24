"""Fused Gemma post-attention residual and RMS norms."""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6


def _baseline(attn_out, residual, post_attention_weight, pre_feedforward_weight):
    a = attn_out.astype(jnp.float32)
    post = (a * jax.lax.rsqrt(jnp.mean(a * a, axis=-1, keepdims=True) + EPS)
            * (1.0 + post_attention_weight.astype(jnp.float32))).astype(jnp.bfloat16)
    h = residual + post
    x = h.astype(jnp.float32)
    x_ffn = (x * jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + EPS)
             * (1.0 + pre_feedforward_weight.astype(jnp.float32))).astype(jnp.bfloat16)
    return h, x_ffn


def _kernel(attn_ref, residual_ref, post_w_ref, pre_w_ref, h_ref, x_ffn_ref):
    a = attn_ref[...].astype(jnp.float32)
    post = (a * jax.lax.rsqrt(jnp.mean(a * a, axis=-1, keepdims=True) + EPS)
            * (1.0 + post_w_ref[...].astype(jnp.float32))).astype(jnp.bfloat16)
    h = residual_ref[...] + post
    h_ref[...] = h
    x = h.astype(jnp.float32)
    x_ffn = (x * jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + EPS)
             * (1.0 + pre_w_ref[...].astype(jnp.float32))).astype(jnp.bfloat16)
    x_ffn_ref[...] = x_ffn


def _fused(attn_out, residual, post_attention_weight, pre_feedforward_weight, rows):
    tokens, hidden = attn_out.shape
    grid = (tokens // rows,)
    specs = [
        pl.BlockSpec((rows, hidden), lambda i: (i, 0)),
        pl.BlockSpec((rows, hidden), lambda i: (i, 0)),
        pl.BlockSpec((hidden,), lambda i: (0,)),
        pl.BlockSpec((hidden,), lambda i: (0,)),
    ]
    out_specs = [specs[0], specs[1]]
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        _kernel,
        grid=grid,
        in_specs=specs,
        out_specs=out_specs,
        out_shape=[jax.ShapeDtypeStruct(attn_out.shape, attn_out.dtype),
                   jax.ShapeDtypeStruct(attn_out.shape, attn_out.dtype)],
        **kwargs,
    )(attn_out, residual, post_attention_weight, pre_feedforward_weight)


def run(attn_out, residual, post_attention_weight, pre_feedforward_weight):
    tokens, hidden = attn_out.shape
    if tokens == 8192 and hidden == 5376:
        return _fused(attn_out, residual, post_attention_weight,
                      pre_feedforward_weight, 64)
    return _baseline(attn_out, residual, post_attention_weight, pre_feedforward_weight)

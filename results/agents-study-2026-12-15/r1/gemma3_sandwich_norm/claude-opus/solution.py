"""Fused Gemma3 sandwich norm: one Pallas pass reads attn_out/residual once and writes h and x_ffn."""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6


def _kernel(a_ref, r_ref, w1_ref, w2_ref, h_ref, x_ref, *, inv_h):
    a = a_ref[...].astype(jnp.float32)
    inv1 = jax.lax.rsqrt(jnp.sum(a * a, axis=-1, keepdims=True) * inv_h + EPS)
    w1 = 1.0 + w1_ref[...].astype(jnp.float32)
    post = (a * inv1 * w1).astype(jnp.bfloat16)
    h = (r_ref[...].astype(jnp.float32) + post.astype(jnp.float32)).astype(jnp.bfloat16)
    h_ref[...] = h
    hf = h.astype(jnp.float32)
    inv2 = jax.lax.rsqrt(jnp.sum(hf * hf, axis=-1, keepdims=True) * inv_h + EPS)
    w2 = 1.0 + w2_ref[...].astype(jnp.float32)
    x_ref[...] = (hf * inv2 * w2).astype(jnp.bfloat16)


def _row_tile(tokens, hidden):
    if tokens <= 64:
        tm = 32 if tokens % 32 == 0 and tokens > 32 else tokens
        return tm
    # ~1.4 MiB per bf16 block at hidden=5376
    target = max(16, (128 * 5376) // max(hidden, 1))
    tm = 16
    while tm * 2 <= target and tokens % (tm * 2) == 0:
        tm *= 2
    if tokens % tm != 0:
        return tokens if tokens <= 256 else tm
    return tm


def run(attn_out, residual, post_attention_weight, pre_feedforward_weight):
    tokens, hidden = attn_out.shape
    tm = _row_tile(tokens, hidden)
    grid = (pl.cdiv(tokens, tm),)
    w1 = post_attention_weight.reshape(1, hidden)
    w2 = pre_feedforward_weight.reshape(1, hidden)
    row_spec = pl.BlockSpec((tm, hidden), lambda i: (i, 0))
    w_spec = pl.BlockSpec((1, hidden), lambda i: (0, 0))
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    out_sd = jax.ShapeDtypeStruct((tokens, hidden), jnp.bfloat16)
    return pl.pallas_call(
        functools.partial(_kernel, inv_h=1.0 / hidden),
        grid=grid,
        in_specs=[row_spec, row_spec, w_spec, w_spec],
        out_specs=[row_spec, row_spec],
        out_shape=[out_sd, out_sd],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=48 * 1024 * 1024,
        ),
        cost_estimate=pl.CostEstimate(
            flops=10 * tokens * hidden,
            transcendentals=2 * tokens,
            bytes_accessed=8 * tokens * hidden + 4 * hidden,
        ),
        **kwargs,
    )(attn_out, residual, w1, w2)

"""Fused Gemma3 sandwich norm: one Pallas pass reads attn_out + residual, writes h and x_ffn."""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6


def _kernel(a_ref, r_ref, w1_ref, w2_ref, h_ref, x_ref, *, sub, nsub):
    w1 = 1.0 + w1_ref[...].astype(jnp.float32)
    w2 = 1.0 + w2_ref[...].astype(jnp.float32)
    inv_n = 1.0 / a_ref.shape[-1]

    def body(i, carry):
        rows = pl.ds(pl.multiple_of(i * sub, sub), sub) if nsub > 1 else slice(None)
        x = a_ref[rows, :].astype(jnp.float32)
        ms = jnp.sum(x * x, axis=-1, keepdims=True) * inv_n
        post = (x * jax.lax.rsqrt(ms + EPS) * w1).astype(jnp.bfloat16)
        h = (r_ref[rows, :].astype(jnp.float32) + post.astype(jnp.float32)).astype(jnp.bfloat16)
        h_ref[rows, :] = h
        hf = h.astype(jnp.float32)
        ms2 = jnp.sum(hf * hf, axis=-1, keepdims=True) * inv_n
        x_ref[rows, :] = (hf * jax.lax.rsqrt(ms2 + EPS) * w2).astype(x_ref.dtype)
        return carry

    if nsub > 1:
        jax.lax.fori_loop(0, nsub, body, 0, unroll=False)
    else:
        body(0, 0)


def _plan(tokens):
    if tokens >= 1024 and tokens % 256 == 0:
        return 256, 32
    if tokens % 16 == 0 and tokens >= 32:
        tm = 16 if tokens <= 128 else 64
        while tokens % tm:
            tm //= 2
        return tm, min(tm, 16)
    return tokens, tokens


def run(attn_out, residual, post_attention_weight, pre_feedforward_weight):
    tokens, hidden = attn_out.shape
    tm, sub = _plan(tokens)
    nsub = tm // sub
    w1 = post_attention_weight.reshape(1, hidden)
    w2 = pre_feedforward_weight.reshape(1, hidden)
    row = pl.BlockSpec((tm, hidden), lambda i: (i, 0))
    wspec = pl.BlockSpec((1, hidden), lambda i: (0, 0))
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    out = jax.ShapeDtypeStruct((tokens, hidden), jnp.bfloat16)
    nbytes = tokens * hidden * 2 * 4 + hidden * 4
    return pl.pallas_call(
        functools.partial(_kernel, sub=sub, nsub=nsub),
        grid=(tokens // tm,),
        in_specs=[row, row, wspec, wspec],
        out_specs=[row, row],
        out_shape=[out, out],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",), vmem_limit_bytes=48 * 1024 * 1024),
        cost_estimate=pl.CostEstimate(flops=10 * tokens * hidden,
                                      transcendentals=2 * tokens, bytes_accessed=nbytes),
        **kwargs,
    )(attn_out, residual, w1, w2)

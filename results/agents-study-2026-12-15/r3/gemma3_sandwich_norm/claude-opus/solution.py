"""Gemma3 sandwich norm: one fused Pallas TPU kernel, row-tiled, single HBM pass."""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6


def _kernel(a_ref, r_ref, wp_ref, wf_ref, h_ref, x_ref, *, inv_h):
    a = a_ref[...].astype(jnp.float32)
    wp = 1.0 + wp_ref[...].astype(jnp.float32)
    wf = 1.0 + wf_ref[...].astype(jnp.float32)
    ms = jnp.sum(a * a, axis=-1, keepdims=True) * inv_h
    post = (a * jax.lax.rsqrt(ms + EPS) * wp).astype(jnp.bfloat16)
    h = (r_ref[...].astype(jnp.float32) + post.astype(jnp.float32)).astype(jnp.bfloat16)
    h_ref[...] = h
    hf = h.astype(jnp.float32)
    ms2 = jnp.sum(hf * hf, axis=-1, keepdims=True) * inv_h
    x_ref[...] = (hf * jax.lax.rsqrt(ms2 + EPS) * wf).astype(jnp.bfloat16)


def _pick_block(t, hidden):
    if t % 8 != 0:
        return t
    if t <= 64:
        cand = 16
    else:
        # ~1.4 MiB per bf16 block at hidden=5376
        cand = max(8, (128 * 5376) // max(hidden, 1) // 8 * 8)
    cand = min(cand, t)
    while t % cand:
        cand -= 8
    return cand


def run(attn_out, residual, post_attention_weight, pre_feedforward_weight):
    t, hd = attn_out.shape
    tb = _pick_block(t, hd)
    wp = post_attention_weight.reshape(1, hd)
    wf = pre_feedforward_weight.reshape(1, hd)
    row = pl.BlockSpec((tb, hd), lambda i: (i, 0))
    wspec = pl.BlockSpec((1, hd), lambda i: (0, 0))
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    out_sds = jax.ShapeDtypeStruct((t, hd), jnp.bfloat16)
    return pl.pallas_call(
        functools.partial(_kernel, inv_h=1.0 / hd),
        grid=(t // tb,),
        in_specs=[row, row, wspec, wspec],
        out_specs=[row, row],
        out_shape=[out_sds, out_sds],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",), vmem_limit_bytes=48 * 1024 * 1024),
        **kwargs,
    )(attn_out, residual, wp, wf)

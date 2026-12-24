"""Qwen3 QKV projection + per-head Q/K RMSNorm + split-half RoPE for TPU v7x.

Projections stay on XLA's MXU path (same graph as the baseline).  For large token counts the
whole Q/K post-processing (RMSNorm, weight, RoPE, with the contract's bf16 rounding points) runs
in ONE fused Pallas pass over VMEM instead of several XLA passes over HBM.  Small token counts
(decode, odd sizes) keep the baseline graph, which is weight-streaming bound.
"""
import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6
THETA = 1000000.0

_TB = 256   # tokens per pipeline block
_RC = 16    # rows per inner-loop chunk (one bf16 vreg / two f32 vregs per head)
_F32 = jnp.float32
_BF16 = jnp.bfloat16


# ----------------------------------------------------------------------------- baseline graph
def _mm(x, w):
    return jnp.dot(x, w, preferred_element_type=jnp.float32).astype(jnp.bfloat16)


def _rmsnorm(x, weight):
    xf = x.astype(jnp.float32)
    normed = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return weight * normed.astype(jnp.bfloat16)


def _apply_rope(x, cos, sin):
    dim = x.shape[-1]
    rotated = jnp.concatenate([-x[..., dim // 2:], x[..., :dim // 2]], axis=-1)
    return x * cos[:, None, :] + rotated * sin[:, None, :]


def _run_xla(x, wq, wk, wv, q_norm, k_norm, positions):
    tokens, dim = x.shape[0], q_norm.shape[0]
    q = _rmsnorm(_mm(x, wq).reshape(tokens, -1, dim), q_norm)
    k = _rmsnorm(_mm(x, wk).reshape(tokens, -1, dim), k_norm)
    v = _mm(x, wv).reshape(tokens, -1, dim)
    inv_freq = 1.0 / (THETA ** (jnp.arange(0, dim, 2, dtype=jnp.float32) / dim))
    freqs = positions.astype(jnp.float32)[:, None] * inv_freq
    angles = jnp.concatenate([freqs, freqs], axis=-1)
    cos, sin = jnp.cos(angles).astype(jnp.bfloat16), jnp.sin(angles).astype(jnp.bfloat16)
    return _apply_rope(q, cos, sin), _apply_rope(k, cos, sin), v


# ----------------------------------------------------------------------------- fused Pallas pass
def _post_kernel(q_ref, k_ref, cos_ref, sin_ref, wq_ref, wk_ref, qo_ref, ko_ref, *, nq, nk, dim, tb):
    wq = wq_ref[...]  # (_RC, dim) f32, bf16-valued
    wk = wk_ref[...]
    half = dim // 2
    inv_dim = 1.0 / dim

    def body(c, carry):
        r = pl.multiple_of(c * _RC, _RC)
        rows = pl.ds(r, _RC)
        cos = cos_ref[rows, :]  # f32, bf16-valued
        sin = sin_ref[rows, :]  # f32, bf16-valued, first half negated

        def head(in_ref, out_ref, w, h):
            cols = pl.ds(h * dim, dim)
            xf = in_ref[rows, cols].astype(_F32)
            ms = jnp.sum(xf * xf, axis=1, keepdims=True) * inv_dim + EPS
            normed = (xf * jax.lax.rsqrt(ms)).astype(_BF16).astype(_F32)
            y = (w * normed).astype(_BF16).astype(_F32)
            a = (y * cos).astype(_BF16).astype(_F32)
            b = (pltpu.roll(y, half, 1) * sin).astype(_BF16).astype(_F32)
            out_ref[rows, cols] = (a + b).astype(_BF16)

        for h in range(nq):
            head(q_ref, qo_ref, wq, h)
        for h in range(nk):
            head(k_ref, ko_ref, wk, h)
        return carry

    jax.lax.fori_loop(0, tb // _RC, body, 0)


def _run_fused(x, wq, wk, wv, q_norm, k_norm, positions):
    tokens, dim = x.shape[0], q_norm.shape[0]
    half = dim // 2
    q2 = _mm(x, wq)  # [tokens, q_width] bf16
    k2 = _mm(x, wk)
    v = _mm(x, wv).reshape(tokens, -1, dim)
    qw, kw = q2.shape[1], k2.shape[1]

    # RoPE tables: float32 products / cos / sin on the 64 distinct frequencies, rounded to bf16.
    exponent = np.arange(0, dim, 2, dtype=np.float32) / np.float32(dim)
    inv_freq = np.reciprocal(np.power(np.float32(THETA), exponent)).astype(np.float32)
    freqs = positions.astype(_F32)[:, None] * jnp.asarray(inv_freq)
    c = jnp.cos(freqs).astype(_BF16).astype(_F32)
    s = jnp.sin(freqs).astype(_BF16).astype(_F32)
    cos_t = jnp.concatenate([c, c], axis=-1)    # [tokens, dim]
    sin_t = jnp.concatenate([-s, s], axis=-1)   # rotate_half's sign folded into the table

    wq_t = jnp.broadcast_to(q_norm.astype(_F32)[None, :], (_RC, dim))
    wk_t = jnp.broadcast_to(k_norm.astype(_F32)[None, :], (_RC, dim))

    tb = _TB
    kernel = functools.partial(_post_kernel, nq=qw // dim, nk=kw // dim, dim=dim, tb=tb)
    row = lambda i: (i, 0)
    fixed = lambda i: (0, 0)
    extra = {}
    if jax.default_backend() != "tpu":
        extra["interpret"] = pltpu.InterpretParams()
    q_out, k_out = pl.pallas_call(
        kernel,
        grid=(tokens // tb,),
        in_specs=[
            pl.BlockSpec((tb, qw), row),
            pl.BlockSpec((tb, kw), row),
            pl.BlockSpec((tb, dim), row),
            pl.BlockSpec((tb, dim), row),
            pl.BlockSpec((_RC, dim), fixed),
            pl.BlockSpec((_RC, dim), fixed),
        ],
        out_specs=[
            pl.BlockSpec((tb, qw), row),
            pl.BlockSpec((tb, kw), row),
        ],
        out_shape=[
            jax.ShapeDtypeStruct((tokens, qw), _BF16),
            jax.ShapeDtypeStruct((tokens, kw), _BF16),
        ],
        **extra,
    )(q2, k2, cos_t, sin_t, wq_t, wk_t)
    return q_out.reshape(tokens, -1, dim), k_out.reshape(tokens, -1, dim), v


def run(x, wq, wk, wv, q_norm, k_norm, positions):
    tokens, dim = x.shape[0], q_norm.shape[0]
    fused_ok = (
        tokens >= 1024
        and tokens % _TB == 0
        and dim == 128
        and wq.shape[1] % dim == 0
        and wk.shape[1] % dim == 0
        and x.dtype == jnp.bfloat16
    )
    if fused_ok:
        return _run_fused(x, wq, wk, wv, q_norm, k_norm, positions)
    return _run_xla(x, wq, wk, wv, q_norm, k_norm, positions)

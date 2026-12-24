"""Causal flash attention forward, Pallas TPU kernel.

Grid (batch, heads, q_blocks). K and V of one head live whole in VMEM (their block index depends
only on (b, h), so they are fetched once per head). Each grid step handles bq query rows:
  phase 1: fully visible kv chunks [0, i*bq) in chunks of bk, no mask (fori_loop);
  phase 2: the bq x bq diagonal block, tiled into bd x bd sub-tiles, skipping the ones above the
           diagonal and masking only the bd x bd diagonal sub-tiles.
Online softmax in float32 with exp2; q is pre-scaled by log2(e)/sqrt(d).
"""
import functools
import math

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_NEG = -1e30


def _pick_blocks(s):
    if s <= 1024:
        bq = s
    else:
        bq = next(b for b in (1024, 512, 256, 128) if s % b == 0)
    bd = 256 if bq % 256 == 0 else 128
    bk = 512 if bq % 512 == 0 else bd
    return bq, bd, bk


def _step(q, k, v, m, l, acc, mask=None):
    s = jax.lax.dot_general(q, k, (((1,), (1,)), ((), ())),
                            preferred_element_type=jnp.float32)
    if mask is not None:
        s = jnp.where(mask, s, -jnp.inf)
    m_new = jnp.maximum(m, jnp.max(s, axis=1, keepdims=True))
    alpha = jnp.exp2(m - m_new)
    p = jnp.exp2(s - m_new)
    l_new = alpha * l + jnp.sum(p, axis=1, keepdims=True)
    acc_new = alpha * acc + jnp.dot(p.astype(v.dtype), v, preferred_element_type=jnp.float32)
    return m_new, l_new, acc_new


def _kernel(q_ref, k_ref, v_ref, o_ref, *, bq, bd, bk, c):
    i = pl.program_id(2)
    d = q_ref.shape[-1]
    q = (q_ref[...].astype(jnp.float32) * c).astype(k_ref.dtype)

    m = jnp.full((bq, 1), _NEG, jnp.float32)
    l = jnp.zeros((bq, 1), jnp.float32)
    acc = jnp.zeros((bq, d), jnp.float32)

    n_full = i * (bq // bk)

    def body(j, carry):
        m, l, acc = carry
        start = pl.multiple_of(j * bk, bk)
        k = k_ref[pl.ds(start, bk), :]
        v = v_ref[pl.ds(start, bk), :]
        return _step(q, k, v, m, l, acc)

    m, l, acc = jax.lax.fori_loop(0, n_full, body, (m, l, acc))

    base = pl.multiple_of(i * bq, bq)
    r = bq // bd
    row = jax.lax.broadcasted_iota(jnp.int32, (bd, bd), 0)
    col = jax.lax.broadcasted_iota(jnp.int32, (bd, bd), 1)
    diag_mask = col <= row
    for t in range(r):
        rs = slice(t * bd, (t + 1) * bd)
        qt, mt, lt, at = q[rs], m[rs], l[rs], acc[rs]
        for u in range(t + 1):
            start = base + u * bd
            k = k_ref[pl.ds(start, bd), :]
            v = v_ref[pl.ds(start, bd), :]
            mt, lt, at = _step(qt, k, v, mt, lt, at, diag_mask if u == t else None)
        o_ref[rs, :] = (at / lt).astype(o_ref.dtype)


def run(q, k, v):
    b, h, s, d = q.shape
    bq, bd, bk = _pick_blocks(s)
    c = (d ** -0.5) * math.log2(math.e)
    kern = functools.partial(_kernel, bq=bq, bd=bd, bk=bk, c=c)
    extra = {}
    if jax.default_backend() != "tpu":
        extra["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        kern,
        grid=(b, h, s // bq),
        in_specs=[
            pl.BlockSpec((None, None, bq, d), lambda bi, hi, qi: (bi, hi, qi, 0)),
            pl.BlockSpec((None, None, s, d), lambda bi, hi, qi: (bi, hi, 0, 0)),
            pl.BlockSpec((None, None, s, d), lambda bi, hi, qi: (bi, hi, 0, 0)),
        ],
        out_specs=pl.BlockSpec((None, None, bq, d), lambda bi, hi, qi: (bi, hi, qi, 0)),
        out_shape=jax.ShapeDtypeStruct(q.shape, q.dtype),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "arbitrary"),
            vmem_limit_bytes=48 * 1024 * 1024),
        **extra,
    )(q, k, v)

"""Pallas TPU sliding-window (128) attention with denominator-only sinks (gpt-oss).

One grid step = one block of 128 query tokens for all heads.  Keys/values come from the
previous and current 128-token blocks.  Two query heads (one 128-lane tile of q) are processed
together: q is lane-masked into a (256, 128) stack [head0 rows; head1 rows] and multiplied with
a lane-duplicated K tile [k_g | k_g], giving per-head scores without any lane relayout.  The
PV product against [v_g | v_g] gives each head's output in both lane halves; a lane select
merges them back into a lane-dense (128, 128) output tile.
"""
import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

WINDOW = 128
TQ = 128
D = 64
SCALE = 0.125


def _kernel(sinks_ref, q_ref, kp_ref, kc_ref, vp_ref, vc_ref, o_ref, *, heads, group,
            tokens):
    i = pl.program_id(1)
    lane = jax.lax.broadcasted_iota(jnp.int32, (TQ, 128), 1)
    lo = lane < D

    # mask over (256 rows = 2 heads x 128 queries, 256 keys = prev block | cur block)
    r = jax.lax.broadcasted_iota(jnp.int32, (2 * TQ, 2 * TQ), 0) % TQ
    c = jax.lax.broadcasted_iota(jnp.int32, (2 * TQ, 2 * TQ), 1)
    prev_ok = (c < TQ) & (c > r) & (i > 0)
    cur_ok = (c >= TQ) & (c - TQ <= r)
    mask = prev_ok | cur_ok
    row_lo = jax.lax.broadcasted_iota(jnp.int32, (2 * TQ, 1), 0) < TQ

    tail = tokens % TQ != 0
    if tail:
        kv_row = jax.lax.broadcasted_iota(jnp.int32, (TQ, 128), 0) + i * TQ

    def dup(ref, g, zero_tail):
        w = ref[0, :, (g // 2) * 128:(g // 2) * 128 + 128]
        rw = pltpu.roll(w, D, 1)
        out = jnp.where(lo, w, rw) if g % 2 == 0 else jnp.where(lo, rw, w)
        if zero_tail:
            out = jnp.where(kv_row < tokens, out, jnp.zeros_like(out))
        return out

    kvh = heads // group
    for g in range(kvh):
        kk = jnp.concatenate([dup(kp_ref, g, False), dup(kc_ref, g, False)], axis=0)
        kk = kk * jnp.asarray(SCALE, kk.dtype)  # exact power-of-two scale
        vv = jnp.concatenate([dup(vp_ref, g, False), dup(vc_ref, g, tail)], axis=0)
        for hp in range(g * group // 2, (g + 1) * group // 2):
            qw = q_ref[0, :, hp * 128:(hp + 1) * 128]
            zero = jnp.zeros_like(qw)
            qs = jnp.concatenate([jnp.where(lo, qw, zero), jnp.where(lo, zero, qw)], axis=0)
            s = jax.lax.dot_general(qs, kk, (((1,), (1,)), ((), ())),
                                    preferred_element_type=jnp.float32)
            s = s.astype(jnp.bfloat16).astype(jnp.float32)
            s = jnp.where(mask, s, -jnp.inf)
            sink = jnp.where(row_lo, sinks_ref[2 * hp], sinks_ref[2 * hp + 1])
            m = jnp.maximum(jnp.max(s, axis=1, keepdims=True), sink)
            p = jnp.exp(s - m)
            l = jnp.sum(p, axis=1, keepdims=True) + jnp.exp(sink - m)
            o = jnp.dot(p.astype(jnp.bfloat16), vv, preferred_element_type=jnp.float32)
            o = o * pl.reciprocal(l, approx=False)
            o_ref[0, :, hp * 128:(hp + 1) * 128] = jnp.where(
                lo, o[:TQ], o[TQ:]).astype(o_ref.dtype)


def run(q, k, v, sinks):
    batch, tokens, heads, d = q.shape
    kvh = k.shape[2]
    group = heads // kvh
    assert d == D and group % 2 == 0
    k2 = k.reshape(batch, tokens, kvh * D)
    v2 = v.reshape(batch, tokens, kvh * D)
    if kvh % 2:
        pad = ((0, 0), (0, 0), (0, D))
        k2, v2 = jnp.pad(k2, pad), jnp.pad(v2, pad)
    kw = k2.shape[2]
    q2 = q.reshape(batch, tokens, heads * D)
    nq = pl.cdiv(tokens, TQ)

    kern = functools.partial(_kernel, heads=heads, group=group, tokens=tokens)
    cur = lambda b, i, s: (b, i, 0)
    prev = lambda b, i, s: (b, jnp.maximum(i - 1, 0), 0)
    extra = {}
    if jax.default_backend() != "tpu":
        extra["interpret"] = pltpu.InterpretParams()
    out = pl.pallas_call(
        kern,
        out_shape=jax.ShapeDtypeStruct((batch, tokens, heads * D), q.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(batch, nq),
            in_specs=[
                pl.BlockSpec((1, TQ, heads * D), cur),
                pl.BlockSpec((1, TQ, kw), prev),
                pl.BlockSpec((1, TQ, kw), cur),
                pl.BlockSpec((1, TQ, kw), prev),
                pl.BlockSpec((1, TQ, kw), cur),
            ],
            out_specs=pl.BlockSpec((1, TQ, heads * D), cur),
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel"),
            vmem_limit_bytes=48 * 1024 * 1024),
        **extra,
    )(sinks.astype(jnp.float32), q2, k2, k2, v2, v2)
    return out.reshape(batch, tokens, heads, D)

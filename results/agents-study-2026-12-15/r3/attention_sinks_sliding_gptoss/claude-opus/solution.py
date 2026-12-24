"""Pallas TPU sliding-window (128) causal attention with denominator-only sinks (gpt-oss)."""
import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

WINDOW = 128
CH = 128  # query/key chunk; equals WINDOW so each chunk sees exactly (prev chunk, diag chunk)
D = 64
NEG = -1e30


def _kernel(sink_ref, q_ref, kp_ref, vp_ref, k_ref, v_ref, o_ref, *, n_chunks, heads_blk, group):
    i = pl.program_id(1)
    gb = pl.program_id(2)
    r = jax.lax.broadcasted_iota(jnp.int32, (CH, CH), 0)
    c = jax.lax.broadcasted_iota(jnp.int32, (CH, CH), 1)
    diag_ok = c <= r
    prev_ok = c > r
    first_prev_ok = jnp.logical_and(prev_ok, i > 0)
    dn = (((1,), (1,)), ((), ()))

    for ch in range(n_chunks):
        r0 = ch * CH
        pmask = first_prev_ok if ch == 0 else prev_ok
        outs = []
        for h in range(heads_blk):
            g = h // group
            qh = q_ref[0, r0:r0 + CH, h * D:(h + 1) * D] * jnp.bfloat16(0.125)  # exact
            kd = k_ref[0, r0:r0 + CH, g * D:(g + 1) * D]
            vd = v_ref[0, r0:r0 + CH, g * D:(g + 1) * D]
            if ch == 0:
                kp = kp_ref[0, :, g * D:(g + 1) * D]
                vp = vp_ref[0, :, g * D:(g + 1) * D]
            else:
                kp = k_ref[0, r0 - CH:r0, g * D:(g + 1) * D]
                vp = v_ref[0, r0 - CH:r0, g * D:(g + 1) * D]
            sd = jax.lax.dot_general(qh, kd, dn, preferred_element_type=jnp.float32)
            sp = jax.lax.dot_general(qh, kp, dn, preferred_element_type=jnp.float32)
            sd = sd.astype(jnp.bfloat16).astype(jnp.float32)
            sp = sp.astype(jnp.bfloat16).astype(jnp.float32)
            sd = jnp.where(diag_ok, sd, NEG)
            sp = jnp.where(pmask, sp, NEG)
            sink = sink_ref[gb * heads_blk + h]
            m = jnp.maximum(jnp.maximum(jnp.max(sd, axis=1, keepdims=True),
                                        jnp.max(sp, axis=1, keepdims=True)), sink)
            pd = jnp.exp(sd - m)
            pp = jnp.exp(sp - m)
            l = (jnp.sum(pd, axis=1, keepdims=True) + jnp.sum(pp, axis=1, keepdims=True)
                 + jnp.exp(sink - m))
            inv = 1.0 / l
            pd = (pd * inv).astype(jnp.bfloat16)
            pp = (pp * inv).astype(jnp.bfloat16)
            o = (jnp.dot(pd, vd, preferred_element_type=jnp.float32)
                 + jnp.dot(pp, vp, preferred_element_type=jnp.float32))
            outs.append(o.astype(jnp.bfloat16))
            if len(outs) == 2:
                o_ref[0, r0:r0 + CH, (h - 1) * D:(h + 1) * D] = jnp.concatenate(outs, axis=1)
                outs = []
        if outs:
            h = heads_blk - 1
            o_ref[0, r0:r0 + CH, h * D:(h + 1) * D] = outs[0]


def run(q, k, v, sinks):
    B, T, H, _ = q.shape
    KV = k.shape[2]
    group = H // KV
    Tp = -(-T // CH) * CH
    if Tp != T:
        pad = ((0, 0), (0, Tp - T), (0, 0), (0, 0))
        q, k, v = jnp.pad(q, pad), jnp.pad(k, pad), jnp.pad(v, pad)
    q2 = q.reshape(B, Tp, H * D)
    k2 = k.reshape(B, Tp, KV * D)
    v2 = v.reshape(B, Tp, KV * D)
    s = sinks.astype(jnp.float32)

    # KV groups per grid step: K/V block lane width must be a multiple of 128 or the full width.
    gpb = KV
    for cand in (2, 4, 8):
        if KV % cand == 0 and (cand * D) % 128 == 0:
            gpb = cand
            break
    heads_blk = gpb * group
    n_gb = KV // gpb
    n_chunks = 2 if Tp % (2 * CH) == 0 else 1
    tq = n_chunks * CH
    nq = Tp // tq

    kern = functools.partial(_kernel, n_chunks=n_chunks, heads_blk=heads_blk, group=group)
    kw = gpb * D
    qw = heads_blk * D
    prev_map = lambda b, i, g: (b, jnp.maximum(i * n_chunks - 1, 0), g)
    cur_map = lambda b, i, g: (b, i, g)
    interpret = pltpu.InterpretParams() if jax.default_backend() != "tpu" else False
    out = pl.pallas_call(
        kern,
        grid=(B, nq, n_gb),
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.SMEM),
            pl.BlockSpec((1, tq, qw), cur_map),
            pl.BlockSpec((1, CH, kw), prev_map),
            pl.BlockSpec((1, CH, kw), prev_map),
            pl.BlockSpec((1, tq, kw), cur_map),
            pl.BlockSpec((1, tq, kw), cur_map),
        ],
        out_specs=pl.BlockSpec((1, tq, qw), cur_map),
        out_shape=jax.ShapeDtypeStruct((B, Tp, H * D), q.dtype),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "parallel")),
        interpret=interpret,
    )(s, q2, k2, v2, k2, v2)
    out = out.reshape(B, Tp, H, D)
    if Tp != T:
        out = out[:, :T]
    return out

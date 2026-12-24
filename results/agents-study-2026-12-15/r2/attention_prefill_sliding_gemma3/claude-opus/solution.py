"""Sliding-window (1024) GQA prefill attention for Gemma 3 as one Pallas TPU kernel.

Grid: (batch, kv_head, query block of TQ rows). The whole K/V column of one kv head stays resident
in VMEM across the query blocks of that head (index map ignores the query block). Inside a step the
query block is processed in 128-row sub-blocks; each sub-block (both Q heads of the group stacked,
256 rows) sees an exact key window of 1024 + 128 keys, so the full softmax row fits in VMEM and is
computed exactly (no online rescaling), matching the HF rounding chain: bf16 QK, bf16 scaled
scores, bf16-min mask, float32 softmax, bf16 probabilities, bf16 PV matmul with f32 accumulation.
The 1/sum normalisation is applied to the [rows, 128] PV result instead of the [rows, keys] tile.
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

SCALE = 168 ** -0.5
WINDOW = 1024
SUB = 128
NEG = float(jnp.finfo(jnp.bfloat16).min)


def _kernel(q_ref, k_ref, v_ref, o_ref, *, tq, w, group, d):
    i = pl.program_id(2)
    col = jax.lax.broadcasted_iota(jnp.int32, (SUB, w), 1)
    row = jax.lax.broadcasted_iota(jnp.int32, (SUB, w), 0)
    for t in range(tq // SUB):
        r = i * tq + t * SUB
        s0 = jnp.maximum(r + SUB - w, 0)
        s0 = pl.multiple_of(s0, SUB)
        kw = k_ref[pl.ds(s0, w), :]
        vw = v_ref[pl.ds(s0, w), :]
        qs = [q_ref[pl.ds(t * SUB, SUB), g * d:(g + 1) * d] for g in range(group)]
        q2 = jnp.concatenate(qs, axis=0) if group > 1 else qs[0]
        s = jax.lax.dot_general(q2, kw, (((1,), (1,)), ((), ())),
                                preferred_element_type=jnp.float32)
        s = s.astype(jnp.bfloat16).astype(jnp.float32) * SCALE
        s = s.astype(jnp.bfloat16).astype(jnp.float32)
        diff = (col + s0) - (row + r)  # key - query
        allowed = (diff <= 0) & (diff > -WINDOW)
        s = s.reshape(group, SUB, w)
        s = jnp.where(allowed[None], s, NEG)
        m = jnp.max(s, axis=-1, keepdims=True)
        p = jnp.exp(s - m)
        l = jnp.sum(p, axis=-1, keepdims=True)
        p = p.astype(jnp.bfloat16).reshape(group * SUB, w)
        o = jnp.dot(p, vw, preferred_element_type=jnp.float32)
        o = o.reshape(group, SUB, d) * (1.0 / l)
        for g in range(group):
            o_ref[pl.ds(t * SUB, SUB), g * d:(g + 1) * d] = o[g].astype(o_ref.dtype)


def run(q, k, v):
    b, t, hq, d = q.shape
    hkv = k.shape[2]
    group = hq // hkv
    tp = -(-t // SUB) * SUB
    if tp != t:
        pad = ((0, 0), (0, tp - t), (0, 0), (0, 0))
        q, k, v = jnp.pad(q, pad), jnp.pad(k, pad), jnp.pad(v, pad)
    tq = next(c for c in (512, 256, 128) if tp % c == 0)
    w = min(WINDOW + SUB, tp)
    q2 = q.reshape(b, tp, hq * d)
    k2 = k.reshape(b, tp, hkv * d)
    v2 = v.reshape(b, tp, hkv * d)
    kern = functools.partial(_kernel, tq=tq, w=w, group=group, d=d)
    interp = {} if jax.default_backend() == "tpu" else {"interpret": pltpu.InterpretParams()}
    out = pl.pallas_call(
        kern,
        grid=(b, hkv, tp // tq),
        in_specs=[
            pl.BlockSpec((None, tq, group * d), lambda bi, h, i: (bi, i, h)),
            pl.BlockSpec((None, tp, d), lambda bi, h, i: (bi, 0, h)),
            pl.BlockSpec((None, tp, d), lambda bi, h, i: (bi, 0, h)),
        ],
        out_specs=pl.BlockSpec((None, tq, group * d), lambda bi, h, i: (bi, i, h)),
        out_shape=jax.ShapeDtypeStruct((b, tp, hq * d), q.dtype),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "arbitrary"),
            vmem_limit_bytes=56 * 1024 * 1024),
        **interp,
    )(q2, k2, v2)
    out = out.reshape(b, tp, hq, d)
    if tp != t:
        out = out[:, :t]
    return out

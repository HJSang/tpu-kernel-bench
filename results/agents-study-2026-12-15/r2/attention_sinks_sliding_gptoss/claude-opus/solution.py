"""Pallas TPU sliding-window (128) attention with denominator-only sinks (gpt-oss).

Per grid step: one batch row, TQ query rows, 2 KV groups (16 query heads, 1024 q lanes).
Each 128-row query sub-block attends to a 256-key window [q0-128, q0+128); column 0 of
that window (key q0-128) is always outside the window, so it is reused for the sink logit
(injected through a spare contraction lane), and the softmax denominator is produced by the
PV matmul through a block of ones in the augmented V. Heads are processed in lane pairs so
every load/store is a full 128-lane tile.
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

WINDOW = 128
SUB = 128  # query rows per sub-block (== WINDOW)
NT = (((1,), (1,)), ((), ()))  # contract last dims: A @ B.T
NN = (((1,), (0,)), ((), ()))


def _kernel(sink_ref, q_ref, kp_ref, kc_ref, vp_ref, vc_ref, o_ref, *, tq):
    i = pl.program_id(1)
    j = pl.program_id(2)
    bf = jnp.bfloat16
    nsub = tq // SUB

    kk = jnp.concatenate([kp_ref[...], kc_ref[...]], axis=0)  # (tq+128, 128) two groups
    vv = jnp.concatenate([vp_ref[...], vc_ref[...]], axis=0)
    rows_w = tq + SUB
    lane_w = jax.lax.broadcasted_iota(jnp.int32, (rows_w, 128), 1)
    lo_w = lane_w < 64
    kk_r = pltpu.roll(kk, 64, 1)
    vv_r = pltpu.roll(vv, 64, 1)
    zero = jnp.zeros((), bf)
    one = jnp.ones((), bf)
    # group c data placed in low lanes (g_lo) or high lanes (g_hi)
    k_lo = [kk, kk_r]
    k_hi = [kk_r, kk]
    v_lo = [vv, vv_r]
    v_hi = [vv_r, vv]
    kdE = [jnp.where(lo_w, k_lo[c], zero) for c in range(2)]
    kdO = [jnp.where(lo_w, zero, k_hi[c]) for c in range(2)]
    vaE = [jnp.where(lo_w, v_lo[c], one) for c in range(2)]
    vaO = [jnp.where(lo_w, one, v_hi[c]) for c in range(2)]

    # row-0 replacements for a 256-row window slice
    lane_k = jax.lax.broadcasted_iota(jnp.int32, (2 * SUB, 128), 1)
    row_k = jax.lax.broadcasted_iota(jnp.int32, (2 * SUB, 128), 0)
    r0 = row_k == 0
    kE0 = jnp.where(lane_k == 64, one, zero)
    kO0 = jnp.where(lane_k == 0, one, zero)
    vE0 = jnp.where(lane_k < 64, zero, one)
    vO0 = jnp.where(lane_k < 64, one, zero)

    # window mask (row il, col jl): key j = q0s-128+jl, query i = q0s+il
    il = jax.lax.broadcasted_iota(jnp.int32, (SUB, 2 * SUB), 0)
    jl = jax.lax.broadcasted_iota(jnp.int32, (SUB, 2 * SUB), 1)
    base = (jl > il) & (jl <= il + WINDOW)
    col0 = jl == 0
    mask = base | col0
    lo_first = jnp.where(i == 0, SUB, 0)
    mask_first = (base & (jl >= lo_first)) | col0

    lane_q = jax.lax.broadcasted_iota(jnp.int32, (SUB, 128), 1)
    lo_q = lane_q < 64
    neg = jnp.array(-jnp.inf, bf)

    for s in range(nsub):
        msk = mask_first if s == 0 else mask
        kE = [jnp.where(r0, kE0, kdE[c][s * SUB:s * SUB + 2 * SUB]) for c in range(2)]
        kO = [jnp.where(r0, kO0, kdO[c][s * SUB:s * SUB + 2 * SUB]) for c in range(2)]
        vE = [jnp.where(r0, vE0, vaE[c][s * SUB:s * SUB + 2 * SUB]) for c in range(2)]
        vO = [jnp.where(r0, vO0, vaO[c][s * SUB:s * SUB + 2 * SUB]) for c in range(2)]
        for p in range(8):
            c = p // 4
            qq = q_ref[s * SUB:(s + 1) * SUB, p * 128:(p + 1) * 128]
            qs = qq * jnp.array(0.125, bf)
            outs = []
            for par in range(2):
                h = j * 16 + 2 * p + par
                sink = sink_ref[h].astype(bf)
                if par == 0:
                    qh = jnp.where(lo_q, qs, sink)
                    kd, va = kE[c], vE[c]
                else:
                    qh = jnp.where(lo_q, sink, qs)
                    kd, va = kO[c], vO[c]
                sc = jax.lax.dot_general(qh, kd, NT, preferred_element_type=jnp.float32)
                sc = jnp.where(msk, sc.astype(bf), neg)
                mx = jnp.max(sc, axis=1, keepdims=True)
                pr = jnp.exp(sc.astype(jnp.float32) - mx.astype(jnp.float32)).astype(bf)
                outs.append(jax.lax.dot_general(pr, va, NN, preferred_element_type=jnp.float32))
            oE, oO = outs
            numer = jnp.where(lo_q, oE, oO)
            denom = pltpu.roll(jnp.where(lo_q, oO, oE), 64, 1)
            o_ref[s * SUB:(s + 1) * SUB, p * 128:(p + 1) * 128] = (numer / denom).astype(o_ref.dtype)


def _attn(q, k, v, sinks, tq):
    b, t, hq, d = q.shape
    hkv = k.shape[2]
    q2 = q.reshape(b, t, hq * d)
    k2 = k.reshape(b, t, hkv * d)
    v2 = v.reshape(b, t, hkv * d)
    nq = t // tq
    nj = hkv // 2
    r = tq // SUB

    q_spec = pl.BlockSpec((None, tq, 1024), lambda bi, i, jj: (bi, i, jj))
    kp_spec = pl.BlockSpec((None, SUB, 128), lambda bi, i, jj: (bi, jnp.maximum(i * r - 1, 0), jj))
    kc_spec = pl.BlockSpec((None, tq, 128), lambda bi, i, jj: (bi, i, jj))
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    out = pl.pallas_call(
        functools.partial(_kernel, tq=tq),
        grid=(b, nq, nj),
        in_specs=[pl.BlockSpec(memory_space=pltpu.SMEM), q_spec, kp_spec, kc_spec, kp_spec, kc_spec],
        out_specs=q_spec,
        out_shape=jax.ShapeDtypeStruct(q2.shape, q.dtype),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "parallel"),
            vmem_limit_bytes=48 * 1024 * 1024),
        **kwargs,
    )(sinks.astype(jnp.float32), q2, k2, k2, v2, v2)
    return out.reshape(b, t, hq, d)


def run(q, k, v, sinks):
    b, t, hq, d = q.shape
    hkv = k.shape[2]
    g = hq // hkv
    assert g == 8 and d == 64
    tq = 512 if t % 512 == 0 else 256
    tp = -(-t // tq) * tq
    hkv_p = hkv + (hkv % 2)
    if tp != t or hkv_p != hkv:
        q_p = jnp.pad(q, ((0, 0), (0, tp - t), (0, (hkv_p - hkv) * g), (0, 0)))
        k_p = jnp.pad(k, ((0, 0), (0, tp - t), (0, hkv_p - hkv), (0, 0)))
        v_p = jnp.pad(v, ((0, 0), (0, tp - t), (0, hkv_p - hkv), (0, 0)))
        s_p = jnp.pad(sinks, (0, (hkv_p - hkv) * g))
        out = _attn(q_p, k_p, v_p, s_p, tq)
        return out[:, :t, :hq]
    return _attn(q, k, v, sinks, tq)

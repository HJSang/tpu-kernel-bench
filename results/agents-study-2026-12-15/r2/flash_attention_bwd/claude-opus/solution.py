"""Fused causal flash-attention backward (forward recompute + dK/dV/dQ) in one Pallas TPU kernel.

One grid step per (batch, head). The whole head's q, k, v, do sit in VMEM (<= 1 MiB each).
Phase 1 (forward): per q block, online softmax over kv blocks up to the diagonal -> lse and
delta = rowsum(o * do) (o kept in f32), stored lane-major in VMEM scratch.
Phase 2 (backward): per kv block, loop over q blocks from the diagonal on, in transposed
orientation (rows = keys): S^T = K Q^T, P^T = exp(S^T*scale - lse), dV += P^T dO,
dP^T = V dO^T, dS^T = P^T (dP^T - delta), dK += dS^T Q, dQ^T += K^T dS^T (f32 scratch).
All matmuls are bf16 x bf16 with f32 accumulation; only diagonal blocks are masked.
"""
import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_NT = (((1,), (1,)), ((), ()))
_NEG = -1e30


def _kernel(q_ref, k_ref, v_ref, do_ref, dq_ref, dk_ref, dv_ref,
            lse_scr, dlt_scr, dqt_scr, m_scr, l_scr, acc_scr, dk_scr, dv_scr,
            *, blk, n, scale):
    f32, bf16 = jnp.float32, jnp.bfloat16
    d = q_ref.shape[-1]
    row = lax.broadcasted_iota(jnp.int32, (blk, blk), 0)
    col = lax.broadcasted_iota(jnp.int32, (blk, blk), 1)

    # ---------------- forward: lse and delta per q block ----------------
    def fwd_q(i, carry):
        qs = pl.multiple_of(i * blk, blk)
        q = q_ref[pl.ds(qs, blk), :]
        m_scr[...] = jnp.full((blk, 1), _NEG, f32)
        l_scr[...] = jnp.zeros((blk, 1), f32)
        acc_scr[...] = jnp.zeros((blk, d), f32)

        def step(j, masked):
            ks = pl.multiple_of(j * blk, blk)
            k = k_ref[pl.ds(ks, blk), :]
            v = v_ref[pl.ds(ks, blk), :]
            s = lax.dot_general(q, k, _NT, preferred_element_type=f32) * scale
            if masked:
                s = jnp.where(col <= row, s, _NEG)
            m_prev = m_scr[...]
            m_new = jnp.maximum(m_prev, jnp.max(s, axis=1, keepdims=True))
            alpha = jnp.exp(m_prev - m_new)
            p = jnp.exp(s - m_new)
            l_scr[...] = alpha * l_scr[...] + jnp.sum(p, axis=1, keepdims=True)
            acc_scr[...] = alpha * acc_scr[...] + jnp.dot(
                p.astype(bf16), v, preferred_element_type=f32)
            m_scr[...] = m_new

        def body(j, c):
            step(j, False)
            return c

        lax.fori_loop(0, i, body, 0)
        step(i, True)
        l = l_scr[...]
        o = acc_scr[...] / l
        do = do_ref[pl.ds(qs, blk), :].astype(f32)
        dlt = jnp.sum(o * do, axis=1, keepdims=True)
        lse = m_scr[...] + jnp.log(l)
        lse_scr[i] = jnp.broadcast_to(lse, (blk, 128)).T[0:1, :]
        dlt_scr[i] = jnp.broadcast_to(dlt, (blk, 128)).T[0:1, :]
        return carry

    lax.fori_loop(0, n, fwd_q, 0)

    # ---------------- backward ----------------
    dqt_scr[...] = jnp.zeros(dqt_scr.shape, f32)

    def bwd_k(j, carry):
        ks = pl.multiple_of(j * blk, blk)
        k = k_ref[pl.ds(ks, blk), :]
        v = v_ref[pl.ds(ks, blk), :]
        kt = k.astype(f32).T.astype(bf16)  # (d, blk)
        dk_scr[...] = jnp.zeros((blk, d), f32)
        dv_scr[...] = jnp.zeros((blk, d), f32)

        def step(i, masked):
            qs = pl.multiple_of(i * blk, blk)
            q = q_ref[pl.ds(qs, blk), :]
            do = do_ref[pl.ds(qs, blk), :]
            lse = lse_scr[i]  # (1, blk)
            dlt = dlt_scr[i]
            st = lax.dot_general(k, q, _NT, preferred_element_type=f32)  # (keys, queries)
            pt = jnp.exp(st * scale - lse)
            if masked:
                pt = jnp.where(col >= row, pt, 0.0)
            dv_scr[...] += jnp.dot(pt.astype(bf16), do, preferred_element_type=f32)
            dpt = lax.dot_general(v, do, _NT, preferred_element_type=f32)
            dst = (pt * (dpt - dlt)).astype(bf16)
            dk_scr[...] += jnp.dot(dst, q, preferred_element_type=f32)
            dqt_scr[i] += jnp.dot(kt, dst, preferred_element_type=f32)

        def body(i, c):
            step(i, False)
            return c

        step(j, True)
        lax.fori_loop(j + 1, n, body, 0)
        dk_ref[pl.ds(ks, blk), :] = (dk_scr[...] * scale).astype(dk_ref.dtype)
        dv_ref[pl.ds(ks, blk), :] = dv_scr[...].astype(dv_ref.dtype)
        return carry

    lax.fori_loop(0, n, bwd_k, 0)

    def write_dq(i, carry):
        qs = pl.multiple_of(i * blk, blk)
        dq_ref[pl.ds(qs, blk), :] = (dqt_scr[i].T * scale).astype(dq_ref.dtype)
        return carry

    lax.fori_loop(0, n, write_dq, 0)


def run(q, k, v, do):
    B, H, S, D = q.shape
    blk = 256 if S % 256 == 0 else 128
    n = S // blk
    scale = D ** -0.5
    f32 = jnp.float32

    spec = pl.BlockSpec((None, None, S, D), lambda b, h: (b, h, 0, 0))
    kernel = functools.partial(_kernel, blk=blk, n=n, scale=scale)
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    out_shape = [jax.ShapeDtypeStruct(x.shape, x.dtype) for x in (q, k, v)]
    dq, dk, dv = pl.pallas_call(
        kernel,
        grid=(B, H),
        in_specs=[spec, spec, spec, spec],
        out_specs=[spec, spec, spec],
        out_shape=out_shape,
        scratch_shapes=[
            pltpu.VMEM((n, 1, blk), f32),   # lse (lane-major)
            pltpu.VMEM((n, 1, blk), f32),   # delta
            pltpu.VMEM((n, D, blk), f32),   # dq^T accumulator
            pltpu.VMEM((blk, 1), f32),      # m
            pltpu.VMEM((blk, 1), f32),      # l
            pltpu.VMEM((blk, D), f32),      # o accumulator
            pltpu.VMEM((blk, D), f32),      # dk accumulator
            pltpu.VMEM((blk, D), f32),      # dv accumulator
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel"),
            vmem_limit_bytes=48 * 1024 * 1024),
        **kwargs,
    )(q, k, v, do)
    return dq, dk, dv

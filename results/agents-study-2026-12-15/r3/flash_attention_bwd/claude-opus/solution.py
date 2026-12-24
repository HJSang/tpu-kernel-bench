"""Fused causal flash-attention backward (forward recompute + dK/dV/dQ) in one Pallas kernel.

One grid step per (batch, head). The whole head's Q, K, V, dO live in VMEM:
  phase 1: blocked online-softmax forward -> logsumexp and delta = rowsum(O * dO), stored as rows.
  phase 2: for each key block, loop over query blocks on/below the diagonal in transposed form
           (S^T = K Q^T), accumulate dK, dV in registers and dQ in a float32 VMEM scratch.
All matmuls take bf16 operands with float32 accumulation; softmax math is float32.
"""
import functools
import math

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_LOG2E = math.log2(math.e)
_NT = (((1,), (1,)), ((), ()))  # a @ b.T
_TN = (((0,), (0,)), ((), ()))  # a.T @ b


def _kernel(q_ref, k_ref, v_ref, do_ref, dq_ref, dk_ref, dv_ref, stat_ref, dqacc_ref,
            *, blk, nblk, scale):
    c = scale * _LOG2E  # logits in log2 domain: s2 = (q.k) * c
    f32, bf16 = jnp.float32, jnp.bfloat16
    d = q_ref.shape[-1]

    row = lax.broadcasted_iota(jnp.int32, (blk, blk), 0)
    col = lax.broadcasted_iota(jnp.int32, (blk, blk), 1)
    lower = col <= row  # forward orientation: key col <= query row
    upper = row <= col  # transposed orientation: key row <= query col

    def sl(i):
        return pl.ds(pl.multiple_of(i * blk, blk), blk)

    # ---------------- phase 1: forward statistics ----------------
    def fwd_q(qi, carry):
        q = q_ref[sl(qi), :]

        def step(kj, m, l, acc, masked):
            k = k_ref[sl(kj), :]
            v = v_ref[sl(kj), :]
            s = lax.dot_general(q, k, _NT, preferred_element_type=f32) * c
            if masked:
                s = jnp.where(lower, s, -jnp.inf)
            m_new = jnp.maximum(m, jnp.max(s, axis=1, keepdims=True))
            alpha = jnp.exp2(m - m_new)
            p = jnp.exp2(s - m_new)
            l = alpha * l + jnp.sum(p, axis=1, keepdims=True)
            acc = alpha * acc + jnp.dot(p.astype(bf16), v, preferred_element_type=f32)
            return m_new, l, acc

        m0 = jnp.full((blk, 1), -jnp.inf, f32)
        l0 = jnp.zeros((blk, 1), f32)
        a0 = jnp.zeros((blk, d), f32)
        m, l, acc = lax.fori_loop(
            0, qi, lambda kj, st: step(kj, *st, masked=False), (m0, l0, a0))
        m, l, acc = step(qi, m, l, acc, masked=True)

        lse2 = m + jnp.log2(l)  # (blk, 1), log2 domain
        o = acc * pl.reciprocal(l, approx=False)
        delta = jnp.sum(o * do_ref[sl(qi), :].astype(f32), axis=1, keepdims=True)
        lane = lax.broadcasted_iota(jnp.int32, (blk, 128), 1)
        packed = jnp.where(lane == 0, lse2, jnp.where(lane == 1, delta, 0.0))
        stat_ref[:, sl(qi)] = packed.T[0:8, :]
        return carry

    lax.fori_loop(0, nblk, fwd_q, 0)

    # ---------------- phase 2: backward ----------------
    dqacc_ref[...] = jnp.zeros_like(dqacc_ref)

    def bwd_k(kj, carry):
        k = k_ref[sl(kj), :]
        v = v_ref[sl(kj), :]

        def step(qi, dk, dv, masked):
            q = q_ref[sl(qi), :]
            do = do_ref[sl(qi), :]
            lse2 = stat_ref[0:1, sl(qi)]
            delta = stat_ref[1:2, sl(qi)]
            st = lax.dot_general(k, q, _NT, preferred_element_type=f32)  # (k, q)
            pt = jnp.exp2(st * c - lse2)
            if masked:
                pt = jnp.where(upper, pt, 0.0)
            dv = dv + jnp.dot(pt.astype(bf16), do, preferred_element_type=f32)
            dpt = lax.dot_general(v, do, _NT, preferred_element_type=f32)
            dst = (pt * (dpt - delta)).astype(bf16)
            dk = dk + jnp.dot(dst, q, preferred_element_type=f32)
            dqacc_ref[sl(qi), :] += lax.dot_general(dst, k, _TN, preferred_element_type=f32)
            return dk, dv

        z = jnp.zeros((blk, d), f32)
        dk, dv = step(kj, z, z, masked=True)
        dk, dv = lax.fori_loop(
            kj + 1, nblk, lambda qi, st: step(qi, *st, masked=False), (dk, dv))
        dk_ref[sl(kj), :] = (dk * scale).astype(dk_ref.dtype)
        dv_ref[sl(kj), :] = dv.astype(dv_ref.dtype)
        return carry

    lax.fori_loop(0, nblk, bwd_k, 0)
    dq_ref[...] = (dqacc_ref[...] * scale).astype(dq_ref.dtype)


def run(q, k, v, do):
    b, h, s, d = q.shape
    blk = 256 if s % 256 == 0 else 128
    nblk = s // blk
    scale = d ** -0.5

    spec = pl.BlockSpec((None, None, s, d), lambda i, j: (i, j, 0, 0))
    kernel = functools.partial(_kernel, blk=blk, nblk=nblk, scale=scale)
    extra = {}
    if jax.default_backend() != "tpu":
        extra["interpret"] = pltpu.InterpretParams()
    out_shape = [jax.ShapeDtypeStruct(x.shape, x.dtype) for x in (q, k, v)]
    dq, dk, dv = pl.pallas_call(
        kernel,
        grid=(b, h),
        in_specs=[spec] * 4,
        out_specs=[spec] * 3,
        out_shape=out_shape,
        scratch_shapes=[pltpu.VMEM((8, s), jnp.float32), pltpu.VMEM((s, d), jnp.float32)],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel"),
            vmem_limit_bytes=56 * 1024 * 1024,
        ),
        **extra,
    )(q, k, v, do)
    return dq, dk, dv

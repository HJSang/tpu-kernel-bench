"""Fused causal flash-attention backward (forward stats + backward) in one Pallas TPU kernel.

One grid step per (batch, head); the whole head's q, k, v, do sit in VMEM.  For each query block i:
  pass 1 (j <= i): S^T = K_j Q_i^T * scale and dP^T = V_j dO_i^T, kept in VMEM scratch, with online
                   row statistics m, l and delta = rowsum(P * dP) (= rowsum(O * dO)).
  pass 2 (j <= i): P^T = exp(S^T - lse), dS^T = P^T (dP^T - delta),
                   dV_j += P^T dO_i, dK_j += dS^T Q_i, dQ_i^T += K_j^T dS^T.
Everything is computed in the transposed (key-major) orientation so the per-query statistics are lane
rows (1, tq) and every matmul is a plain NN / NT matmul.  5 matmuls per block pair instead of 7.
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_NT = (((1,), (1,)), ((), ()))
_NN = (((1,), (0,)), ((), ()))


def _kernel(q_ref, k_ref, v_ref, do_ref, dq_ref, dk_ref, dv_ref,
            s_scr, dp_scr, dk_acc, dv_acc, kt_scr, dqt_acc, *, t, n, scale):
    f32 = jnp.float32
    def kt_fill(j, c):
        ko = pl.multiple_of(j * t, t)
        kt_scr[:, pl.ds(ko, t)] = k_ref[0, pl.ds(ko, t), :].astype(f32).T.astype(kt_scr.dtype)
        return c

    jax.lax.fori_loop(0, n, kt_fill, 0)
    dk_acc[...] = jnp.zeros_like(dk_acc)
    dv_acc[...] = jnp.zeros_like(dv_acc)

    row = jax.lax.broadcasted_iota(jnp.int32, (t, t), 0)
    col = jax.lax.broadcasted_iota(jnp.int32, (t, t), 1)
    future = row > col  # key (row) after query (col)

    def q_block(i, carry):
        qo = pl.multiple_of(i * t, t)
        qi = q_ref[0, pl.ds(qo, t), :]
        doi = do_ref[0, pl.ds(qo, t), :]

        def p1(j, st, masked):
            m, l, d = st
            ko = pl.multiple_of(j * t, t)
            kj = k_ref[0, pl.ds(ko, t), :]
            vj = v_ref[0, pl.ds(ko, t), :]
            s = jax.lax.dot_general(kj, qi, _NT, preferred_element_type=f32) * scale
            if masked:
                s = jnp.where(future, -jnp.inf, s)
            dp = jax.lax.dot_general(vj, doi, _NT, preferred_element_type=f32)
            s_scr[pl.ds(ko, t), :] = s
            dp_scr[pl.ds(ko, t), :] = dp
            m_new = jnp.maximum(m, jnp.max(s, axis=0, keepdims=True))
            alpha = jnp.exp(m - m_new)
            p = jnp.exp(s - m_new)
            l = alpha * l + jnp.sum(p, axis=0, keepdims=True)
            d = alpha * d + jnp.sum(p * dp, axis=0, keepdims=True)
            return m_new, l, d

        init = (jnp.full((1, t), -1e30, f32), jnp.zeros((1, t), f32), jnp.zeros((1, t), f32))
        st = jax.lax.fori_loop(0, i, lambda j, s_: p1(j, s_, False), init)
        m, l, d = p1(i, st, True)
        lse = m + jnp.log(l)
        delta = d / l

        dqt_acc[...] = jnp.zeros_like(dqt_acc)

        def p2(j, masked):
            ko = pl.multiple_of(j * t, t)
            p = jnp.exp(s_scr[pl.ds(ko, t), :] - lse)
            ds = p * (dp_scr[pl.ds(ko, t), :] - delta)
            if masked:
                ds = jnp.where(future, 0.0, ds)
            pb = p.astype(doi.dtype)
            dsb = ds.astype(qi.dtype)
            dv_acc[pl.ds(ko, t), :] += jax.lax.dot_general(pb, doi, _NN, preferred_element_type=f32)
            dk_acc[pl.ds(ko, t), :] += jax.lax.dot_general(dsb, qi, _NN, preferred_element_type=f32)
            ktj = kt_scr[:, pl.ds(ko, t)]
            dqt_acc[...] += jax.lax.dot_general(ktj, dsb, _NN, preferred_element_type=f32)

        def p2_loop(j, c):
            p2(j, False)
            return c

        jax.lax.fori_loop(0, i, p2_loop, 0)
        p2(i, True)
        dq_ref[0, pl.ds(qo, t), :] = (dqt_acc[...].T * scale).astype(dq_ref.dtype)
        return carry

    jax.lax.fori_loop(0, n, q_block, 0)
    dk_ref[0] = (dk_acc[...] * scale).astype(dk_ref.dtype)
    dv_ref[0] = dv_acc[...].astype(dv_ref.dtype)


def run(q, k, v, do):
    B, H, S, D = q.shape
    t = 256 if S % 256 == 0 else 128
    n = S // t
    BH = B * H
    qf, kf, vf, dof = (x.reshape(BH, S, D) for x in (q, k, v, do))
    spec = pl.BlockSpec((1, S, D), lambda b: (b, 0, 0))
    kw = {}
    if jax.default_backend() != "tpu":
        kw["interpret"] = pltpu.InterpretParams()
    out_sd = jax.ShapeDtypeStruct((BH, S, D), q.dtype)
    dq, dk, dv = pl.pallas_call(
        functools.partial(_kernel, t=t, n=n, scale=D ** -0.5),
        grid=(BH,),
        in_specs=[spec] * 4,
        out_specs=[spec] * 3,
        out_shape=[out_sd] * 3,
        scratch_shapes=[
            pltpu.VMEM((S, t), jnp.float32),   # S^T blocks of the current query block
            pltpu.VMEM((S, t), jnp.float32),   # dP^T blocks
            pltpu.VMEM((S, D), jnp.float32),   # dK accumulator
            pltpu.VMEM((S, D), jnp.float32),   # dV accumulator
            pltpu.VMEM((D, S), q.dtype),       # K^T
            pltpu.VMEM((D, t), jnp.float32),   # dQ^T accumulator
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",), vmem_limit_bytes=56 * 1024 * 1024),
        **kw,
    )(qf, kf, vf, dof)
    return tuple(x.reshape(B, H, S, D) for x in (dq, dk, dv))

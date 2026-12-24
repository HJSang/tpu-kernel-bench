"""Causal flash attention forward as a Pallas TPU kernel.

Grid (batch*heads, q_blocks). K and V for one head live whole in VMEM (their block index only
changes with the head, so they are fetched once per head and prefetched for the next head).
Inside the kernel a loop walks the kv blocks: the fully visible ones without masking, then the
diagonal block(s) with the causal mask. Blocks above the diagonal are never touched.
Online softmax with float32 logits, running max/sum and output accumulator.
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_NEG = -1e30


def _kernel(q_ref, k_ref, v_ref, o_ref, m_sc, l_sc, acc_sc, *, bq, bk, scale, unroll):
    i = pl.program_id(1)
    q = q_ref[...]  # (bq, D) bf16

    m_sc[...] = jnp.full(m_sc.shape, _NEG, jnp.float32)
    l_sc[...] = jnp.zeros(l_sc.shape, jnp.float32)
    acc_sc[...] = jnp.zeros(acc_sc.shape, jnp.float32)

    def step(j, masked):
        start = pl.multiple_of(j * bk, bk)
        k = k_ref[pl.ds(start, bk), :]
        v = v_ref[pl.ds(start, bk), :]
        s = jax.lax.dot_general(q, k, (((1,), (1,)), ((), ())),
                                preferred_element_type=jnp.float32) * scale
        if masked:
            row = i * bq + jax.lax.broadcasted_iota(jnp.int32, (bq, bk), 0)
            col = start + jax.lax.broadcasted_iota(jnp.int32, (bq, bk), 1)
            s = jnp.where(col <= row, s, _NEG)
        m_prev = m_sc[...]
        m_new = jnp.maximum(m_prev, jnp.max(s, axis=1, keepdims=True))
        alpha = jnp.exp(m_prev - m_new)
        p = jnp.exp(s - m_new)
        l_sc[...] = alpha * l_sc[...] + jnp.sum(p, axis=1, keepdims=True)
        pv = jax.lax.dot_general(p.astype(v.dtype), v, (((1,), (0,)), ((), ())),
                                 preferred_element_type=jnp.float32)
        acc_sc[...] = alpha * acc_sc[...] + pv
        m_sc[...] = m_new

    n_full = (i * bq) // bk
    n_mask = max(1, bq // bk)

    def full_body(j, c):
        step(j, False)
        return c

    jax.lax.fori_loop(0, n_full, full_body, 0, unroll=unroll)
    for t in range(n_mask):
        step(n_full + t, True)

    inv = pl.reciprocal(l_sc[...], approx=False)
    o_ref[...] = (acc_sc[...] * inv).astype(o_ref.dtype)


def _blocks(S):
    bk = next(b for b in (512, 256, 128) if S % b == 0)
    bq = next(b for b in (256, 128) if S % b == 0)
    if S <= 2048:
        bk = min(bk, 256)
    return bq, bk


def run(q, k, v):
    B, H, S, D = q.shape
    scale = D ** -0.5
    bq, bk = _blocks(S)
    BH = B * H
    qf = q.reshape(BH, S, D)
    kf = k.reshape(BH, S, D)
    vf = v.reshape(BH, S, D)

    kernel = functools.partial(_kernel, bq=bq, bk=bk, scale=scale, unroll=1)
    extra = {}
    if jax.default_backend() != "tpu":
        extra["interpret"] = pltpu.InterpretParams()
    out = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((BH, S, D), q.dtype),
        grid=(BH, S // bq),
        in_specs=[
            pl.BlockSpec((None, bq, D), lambda h, i: (h, i, 0)),
            pl.BlockSpec((None, S, D), lambda h, i: (h, 0, 0)),
            pl.BlockSpec((None, S, D), lambda h, i: (h, 0, 0)),
        ],
        out_specs=pl.BlockSpec((None, bq, D), lambda h, i: (h, i, 0)),
        scratch_shapes=[
            pltpu.VMEM((bq, 1), jnp.float32),
            pltpu.VMEM((bq, 1), jnp.float32),
            pltpu.VMEM((bq, D), jnp.float32),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "arbitrary"),
            vmem_limit_bytes=48 * 1024 * 1024,
        ),
        **extra,
    )(qf, kf, vf)
    return out.reshape(B, H, S, D)

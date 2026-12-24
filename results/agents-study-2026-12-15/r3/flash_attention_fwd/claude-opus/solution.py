"""Causal flash attention forward as a Pallas TPU kernel.

grid = (batch*heads, seq // bq). Each step owns one q block; the whole K and V of
its (batch, head) sit in VMEM (their block index only changes with the head, so
they are fetched once per head and prefetched under the previous head's work).
Inside the kernel a fori_loop walks the fully visible kv chunks without masking,
then the diagonal chunks are handled (statically unrolled) with the causal mask.
Logits, softmax statistics and the output accumulator are float32.
"""
import functools
import math

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _attn_kernel(q_ref, k_ref, v_ref, o_ref, *, bq, bk, scale):
    i = pl.program_id(1)
    q = q_ref[...]  # (bq, D) bf16
    d = q.shape[-1]

    def step(start, carry, masked):
        m, l, acc = carry
        k = k_ref[pl.ds(start, bk), :]
        v = v_ref[pl.ds(start, bk), :]
        s = lax.dot_general(q, k, (((1,), (1,)), ((), ())),
                            preferred_element_type=jnp.float32) * scale
        if masked:
            row = i * bq + lax.broadcasted_iota(jnp.int32, (bq, bk), 0)
            col = start + lax.broadcasted_iota(jnp.int32, (bq, bk), 1)
            s = jnp.where(col <= row, s, -jnp.inf)
        m_new = jnp.maximum(m, jnp.max(s, axis=-1, keepdims=True))
        alpha = jnp.exp(m - m_new)
        p = jnp.exp(s - m_new)
        l_new = alpha * l + jnp.sum(p, axis=-1, keepdims=True)
        pv = lax.dot_general(p.astype(v.dtype), v, (((1,), (0,)), ((), ())),
                             preferred_element_type=jnp.float32)
        acc_new = alpha * acc + pv
        return m_new, l_new, acc_new

    carry = (jnp.full((bq, 1), -jnp.inf, jnp.float32),
             jnp.zeros((bq, 1), jnp.float32),
             jnp.zeros((bq, d), jnp.float32))

    n_full = i * (bq // bk)  # kv chunks entirely at or below the diagonal

    def body(j, c):
        return step(pl.multiple_of(j * bk, bk), c, masked=False)

    carry = lax.fori_loop(0, n_full, body, carry)
    for t in range(bq // bk):  # diagonal chunks
        carry = step(pl.multiple_of(i * bq + t * bk, bk), carry, masked=True)

    m, l, acc = carry
    o_ref[...] = (acc / l).astype(o_ref.dtype)


def _pick(s, cands):
    for c in cands:
        if s % c == 0:
            return c
    return s


def run(q, k, v):
    b, h, s, d = q.shape
    scale = 1.0 / math.sqrt(d)
    bq = _pick(s, (512, 256, 128))
    bk = _pick(bq, (512, 256, 128))
    bh = b * h
    qf = q.reshape(bh, s, d)
    kf = k.reshape(bh, s, d)
    vf = v.reshape(bh, s, d)

    kernel = functools.partial(_attn_kernel, bq=bq, bk=bk, scale=scale)
    extra = {}
    if jax.default_backend() != "tpu":
        extra["interpret"] = pltpu.InterpretParams()
    out = pl.pallas_call(
        kernel,
        grid=(bh, s // bq),
        in_specs=[
            pl.BlockSpec((None, bq, d), lambda g, i: (g, i, 0)),
            pl.BlockSpec((None, s, d), lambda g, i: (g, 0, 0)),
            pl.BlockSpec((None, s, d), lambda g, i: (g, 0, 0)),
        ],
        out_specs=pl.BlockSpec((None, bq, d), lambda g, i: (g, i, 0)),
        out_shape=jax.ShapeDtypeStruct((bh, s, d), q.dtype),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "arbitrary"),
            vmem_limit_bytes=48 * 1024 * 1024),
        cost_estimate=pl.CostEstimate(
            flops=2 * bh * s * s * d, transcendentals=bh * s * s // 2,
            bytes_accessed=4 * bh * s * d * 2),
        **extra,
    )(qf, kf, vf)
    return out.reshape(b, h, s, d)

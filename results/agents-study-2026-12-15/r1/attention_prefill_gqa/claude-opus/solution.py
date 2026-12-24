"""Causal GQA prefill attention: flash-attention Pallas TPU kernel.

One grid step = (batch, kv-group, query block). All query heads of the KV group are stacked
along rows so each K/V tile feeds a tall matmul; the group's whole K and V stay resident in VMEM
(fetched once per group) and the kernel loops only over KV blocks at or below the diagonal.
"""
import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

SCALE = 128.0 ** -0.5
D = 128


def _kernel(q_ref, k_ref, v_ref, o_ref, *, groups, bs):
    i = pl.program_id(2)
    rows = groups * bs
    q = q_ref[...]  # (bs, groups*D)
    if groups > 1:
        q = jnp.concatenate([q[:, h * D:(h + 1) * D] for h in range(groups)], axis=0)  # (rows, D)
    scale = jnp.asarray(SCALE, jnp.bfloat16)

    def scores(j):
        start = pl.multiple_of(j * bs, bs)
        k = k_ref[pl.ds(start, bs), :]
        s = lax.dot_general(q, k, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32)
        return (s.astype(jnp.bfloat16) * scale).astype(jnp.float32)

    def update(j, s, carry):
        m_prev, l_prev, acc_prev = carry
        start = pl.multiple_of(j * bs, bs)
        v = v_ref[pl.ds(start, bs), :]
        m_new = jnp.maximum(m_prev, jnp.max(s, axis=-1, keepdims=True))
        alpha = jnp.exp(m_prev - m_new)
        p = jnp.exp(s - m_new)
        l_new = alpha * l_prev + jnp.sum(p, axis=-1, keepdims=True)
        pv = jnp.dot(p.astype(jnp.bfloat16), v, preferred_element_type=jnp.float32)
        return m_new, l_new, alpha * acc_prev + pv

    def body(j, carry):
        return update(j, scores(j), carry)

    m0 = jnp.full((rows, 1), -jnp.inf, jnp.float32)
    l0 = jnp.zeros((rows, 1), jnp.float32)
    a0 = jnp.zeros((rows, D), jnp.float32)
    carry = lax.fori_loop(0, i, body, (m0, l0, a0))

    # Diagonal block: causal mask (row position within the block >= column position).
    s = scores(i)
    r = lax.broadcasted_iota(jnp.int32, (rows, bs), 0) % bs
    c = lax.broadcasted_iota(jnp.int32, (rows, bs), 1)
    s = jnp.where(r >= c, s, float(jnp.finfo(jnp.bfloat16).min))
    m, l, acc = update(i, s, carry)

    out = acc * pl.reciprocal(l, approx=False)
    for h in range(groups):
        o_ref[:, h * D:(h + 1) * D] = out[h * bs:(h + 1) * bs].astype(o_ref.dtype)


def run(q, k, v):
    b, t, hq, d = q.shape
    hkv = k.shape[2]
    groups = hq // hkv
    assert d == D

    tp = -(-t // 128) * 128
    bs = min(256, tp)
    tp = -(-tp // bs) * bs
    if tp != t:
        pad = ((0, 0), (0, tp - t), (0, 0), (0, 0))
        q, k, v = jnp.pad(q, pad), jnp.pad(k, pad), jnp.pad(v, pad)

    q2 = q.reshape(b, tp, hq * D)
    k2 = k.reshape(b, tp, hkv * D)
    v2 = v.reshape(b, tp, hkv * D)
    nq = tp // bs

    extra = {}
    if jax.default_backend() != "tpu":
        extra["interpret"] = pltpu.InterpretParams()

    out = pl.pallas_call(
        functools.partial(_kernel, groups=groups, bs=bs),
        grid=(b, hkv, nq),
        in_specs=[
            pl.BlockSpec((None, bs, groups * D), lambda bi, g, i: (bi, i, g)),
            pl.BlockSpec((None, tp, D), lambda bi, g, i: (bi, 0, g)),
            pl.BlockSpec((None, tp, D), lambda bi, g, i: (bi, 0, g)),
        ],
        out_specs=pl.BlockSpec((None, bs, groups * D), lambda bi, g, i: (bi, i, g)),
        out_shape=jax.ShapeDtypeStruct((b, tp, hq * D), q.dtype),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "arbitrary"),
            vmem_limit_bytes=60 * 1024 * 1024,
        ),
        **extra,
    )(q2, k2, v2)
    out = out.reshape(b, tp, hq, D)
    if tp != t:
        out = out[:, :t]
    return out

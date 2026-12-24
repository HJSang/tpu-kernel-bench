"""Causal attention forward for TPU v7x.

Short sequences keep the plain XLA path (it is VMEM-resident and already fast there). Long sequences
run a Pallas kernel: one grid step per (head, query block), the whole head's K and V resident in VMEM,
an in-kernel loop over only the key blocks at or below the diagonal (causal skipping), logits kept in a
[keys, queries] orientation so the softmax reductions run down sublanes instead of across lanes.
"""
import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_MASK = -1e30
_NN = (((1,), (0,)), ((), ()))
_SUB = 8  # sublanes of a float32 vector tile


def _xla(q, k, v):
    scale = q.shape[-1] ** -0.5
    logits = jnp.einsum("bhqd,bhkd->bhqk", q, k, preferred_element_type=jnp.float32) * scale
    visible = jnp.tril(jnp.ones(logits.shape[-2:], bool))
    p = jax.nn.softmax(jnp.where(visible, logits, -jnp.inf), axis=-1)
    o = jnp.einsum("bhqk,bhkd->bhqd", p.astype(v.dtype), v, preferred_element_type=jnp.float32)
    return o.astype(q.dtype)


def _kernel(qt_ref, k_ref, vt_ref, ot_ref, m_ref, l_ref, acc_ref, *, scale, blk):
    # qt_ref [1, D, blk] (queries on lanes), k_ref [1, n, blk, D], vt_ref [1, n, D, blk], ot_ref [1, D, blk]
    i = pl.program_id(1)

    # Diagonal block first: it initialises the running max / sum / accumulator.
    s = lax.dot_general(k_ref[0, i], qt_ref[0], _NN, preferred_element_type=jnp.float32) * scale  # [key, query]
    key_ids = lax.broadcasted_iota(jnp.int32, (blk, blk), 0)
    qry_ids = lax.broadcasted_iota(jnp.int32, (blk, blk), 1)
    s = jnp.where(key_ids <= qry_ids, s, _MASK)
    m = jnp.max(s, axis=0, keepdims=True)  # [1, blk]
    p = jnp.exp(s - m)
    m_ref[...] = jnp.broadcast_to(m, (_SUB, blk))
    l_ref[...] = jnp.broadcast_to(jnp.sum(p, axis=0, keepdims=True), (_SUB, blk))
    acc_ref[...] = lax.dot_general(vt_ref[0, i], p.astype(vt_ref.dtype), _NN,
                                   preferred_element_type=jnp.float32)  # [D, blk]

    # Fully visible key blocks strictly below the diagonal: online softmax update, no mask.
    def body(j, carry):
        s = lax.dot_general(k_ref[0, j], qt_ref[0], _NN, preferred_element_type=jnp.float32) * scale
        m_prev = m_ref[...]
        m_next = jnp.maximum(m_prev, jnp.max(s, axis=0, keepdims=True))  # [_SUB, blk]
        p = jnp.exp(s - m_next[0:1])
        alpha = jnp.exp(m_prev - m_next)
        l_ref[...] = alpha * l_ref[...] + jnp.sum(p, axis=0, keepdims=True)
        acc_ref[...] = alpha[0:1] * acc_ref[...] + lax.dot_general(
            vt_ref[0, j], p.astype(vt_ref.dtype), _NN, preferred_element_type=jnp.float32)
        m_ref[...] = m_next
        return carry

    lax.fori_loop(0, i, body, 0)

    ot_ref[0] = (acc_ref[...] * (1.0 / l_ref[0:1])).astype(ot_ref.dtype)


def _pallas(q, k, v, blk):
    b, h, s, d = q.shape
    bh, n = b * h, s // blk
    qt = jnp.swapaxes(q.reshape(bh, s, d), 1, 2)  # [bh, d, s]
    kb = k.reshape(bh, n, blk, d)
    vt = jnp.swapaxes(v.reshape(bh, n, blk, d), 2, 3)  # [bh, n, d, blk]
    on_tpu = jax.default_backend() == "tpu"
    ot = pl.pallas_call(
        functools.partial(_kernel, scale=d ** -0.5, blk=blk),
        grid=(bh, n),
        in_specs=[
            pl.BlockSpec((1, d, blk), lambda hh, i: (hh, 0, i)),
            pl.BlockSpec((1, n, blk, d), lambda hh, i: (hh, 0, 0, 0)),
            pl.BlockSpec((1, n, d, blk), lambda hh, i: (hh, 0, 0, 0)),
        ],
        out_specs=pl.BlockSpec((1, d, blk), lambda hh, i: (hh, 0, i)),
        out_shape=jax.ShapeDtypeStruct((bh, d, s), q.dtype),
        scratch_shapes=[
            pltpu.VMEM((_SUB, blk), jnp.float32),
            pltpu.VMEM((_SUB, blk), jnp.float32),
            pltpu.VMEM((d, blk), jnp.float32),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary", "arbitrary"), vmem_limit_bytes=48 * 1024 * 1024),
        **({} if on_tpu else {"interpret": pltpu.InterpretParams()}),
    )(qt, kb, vt)
    return jnp.swapaxes(ot, 1, 2).reshape(b, h, s, d)


def _block(seq):
    # The kernel only where XLA is HBM-bound (its seq x seq logits no longer stay in VMEM).
    if seq >= 4096 and seq % 512 == 0:
        return 512
    return None


def run(q, k, v):
    blk = _block(q.shape[2])
    if blk is None or q.shape[3] % 128 != 0:
        return _xla(q, k, v)
    return _pallas(q, k, v, blk)

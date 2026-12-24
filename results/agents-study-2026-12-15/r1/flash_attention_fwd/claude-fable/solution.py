"""Causal attention forward for TPU v7x.

Short sequences (seq < 4096) keep the plain-JAX/XLA path, which is already fused and
fast there.  Long sequences run a Pallas flash-attention kernel that keeps all
seq x seq intermediates in VMEM and never computes blocks above the causal diagonal.
"""
import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_LANES = 128
_MASK_VALUE = -1e30
_TRANS_B = (((1,), (1,)), ((), ()))  # q @ k.T


def _xla_attention(q, k, v):
    scale = q.shape[-1] ** -0.5
    logits = jnp.einsum("bhqd,bhkd->bhqk", q, k, preferred_element_type=jnp.float32) * scale
    visible = jnp.tril(jnp.ones(logits.shape[-2:], bool))
    p = jax.nn.softmax(jnp.where(visible, logits, -jnp.inf), axis=-1)
    o = jnp.einsum("bhqk,bhkd->bhqd", p.astype(v.dtype), v, preferred_element_type=jnp.float32)
    return o.astype(q.dtype)


def _flash_kernel(q_ref, k_ref, v_ref, o_ref, m_ref, l_ref, acc_ref, *, blk, scale):
    """One (head, q block) step: q block [blk, d] against keys 0..(iq+1)*blk of the head."""
    f32 = jnp.float32
    iq = pl.program_id(1)
    q = q_ref[...]  # [blk, d] bf16

    # Diagonal block first: the only one that needs the causal mask. It always holds
    # the row's own (visible) key, so it initialises the running max / sum / output.
    d0 = pl.multiple_of(iq * blk, blk)
    k = k_ref[pl.ds(d0, blk), :]
    v = v_ref[pl.ds(d0, blk), :]
    s = lax.dot_general(q, k, _TRANS_B, preferred_element_type=f32) * scale  # [blk, blk]
    row = lax.broadcasted_iota(jnp.int32, (blk, blk), 0)
    col = lax.broadcasted_iota(jnp.int32, (blk, blk), 1)
    s = jnp.where(col <= row, s, _MASK_VALUE)
    m = jnp.max(s, axis=1)[:, None]  # [blk, 1]
    p = jnp.exp(s - m)
    l = jnp.sum(p, axis=1)[:, None]  # [blk, 1]
    m_ref[...] = lax.broadcast_in_dim(m, m_ref.shape, (0, 1))
    l_ref[...] = lax.broadcast_in_dim(l, l_ref.shape, (0, 1))
    acc_ref[...] = lax.dot(p.astype(v.dtype), v, preferred_element_type=f32)

    # Fully visible keys strictly below the diagonal: online softmax updates, in key
    # blocks of 2*blk (plus one blk-sized block when iq is odd) so the per-update
    # rescaling work is amortised over more logits.
    def update(start, size):
        k = k_ref[pl.ds(start, size), :]
        v = v_ref[pl.ds(start, size), :]
        s = lax.dot_general(q, k, _TRANS_B, preferred_element_type=f32) * scale
        m_prev = m_ref[...]  # [blk, 128], constant along lanes
        m_curr = jnp.max(s, axis=1)[:, None]  # [blk, 1]
        m_next = jnp.maximum(m_prev, m_curr)  # [blk, 128]
        m_col = jnp.max(m_next, axis=1)[:, None]  # [blk, 1]
        p = jnp.exp(s - m_col)
        alpha = jnp.exp(m_prev - m_next)  # [blk, 128]
        l_ref[...] = alpha * l_ref[...] + jnp.sum(p, axis=1)[:, None]
        m_ref[...] = m_next
        acc_ref[...] = alpha * acc_ref[...] + lax.dot(
            p.astype(v.dtype), v, preferred_element_type=f32)

    @pl.when(iq % 2 == 1)
    def _():
        update(pl.multiple_of((iq - 1) * blk, blk), blk)

    @pl.loop(0, iq // 2)
    def _(j):
        update(pl.multiple_of(j * (2 * blk), 2 * blk), 2 * blk)

    o_ref[...] = (acc_ref[...] / l_ref[...]).astype(o_ref.dtype)


def _flash_attention(q, k, v, blk):
    b, h, s, d = q.shape
    n = b * h
    q3, k3, v3 = (x.reshape(n, s, d) for x in (q, k, v))
    kernel = functools.partial(_flash_kernel, blk=blk, scale=d ** -0.5)
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    o = pl.pallas_call(
        kernel,
        grid=(n, s // blk),
        in_specs=[
            pl.BlockSpec((None, blk, d), lambda i, j: (i, j, 0)),
            pl.BlockSpec((None, s, d), lambda i, j: (i, 0, 0)),
            pl.BlockSpec((None, s, d), lambda i, j: (i, 0, 0)),
        ],
        out_specs=pl.BlockSpec((None, blk, d), lambda i, j: (i, j, 0)),
        out_shape=jax.ShapeDtypeStruct((n, s, d), q.dtype),
        scratch_shapes=[
            pltpu.VMEM((blk, _LANES), jnp.float32),  # running max
            pltpu.VMEM((blk, _LANES), jnp.float32),  # running sum
            pltpu.VMEM((blk, d), jnp.float32),  # unnormalised output
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "arbitrary")),
        **kwargs,
    )(q3, k3, v3)
    return o.reshape(b, h, s, d)


def run(q, k, v):
    b, h, s, d = q.shape
    if s >= 4096 and d == _LANES and s % 512 == 0:
        return _flash_attention(q, k, v, 512)
    return _xla_attention(q, k, v)

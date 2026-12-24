"""Causal flash attention forward for TPU v7x.

Long sequences (seq >= 4096) run in a Pallas kernel that never materialises the seq x seq logits in
HBM and skips every key tile above the causal diagonal: grid = (batch*heads, query blocks); the whole
K and V of one head sit in VMEM and an in-kernel loop walks the key tiles 0..i of query block i with
an online softmax (float32 logits / sums / output accumulation, bf16 MXU operands). Only the diagonal
tile needs a mask. Shorter sequences keep the plain XLA path, which is already fast there.
"""
import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_LANES = 128
_MASK_VALUE = -0.7 * float(jnp.finfo(jnp.float32).max)
_TRANS_B = (((1,), (1,)), ((), ()))
_KERNEL_MIN_SEQ = 4096
_TILE = 512
_VMEM_LIMIT = 48 * 1024 * 1024  # K/V of one head (double-buffered) + float32 tile temporaries


def _xla_attention(q, k, v):
    scale = q.shape[-1] ** -0.5
    logits = jnp.einsum("bhqd,bhkd->bhqk", q, k, preferred_element_type=jnp.float32) * scale
    visible = jnp.tril(jnp.ones(logits.shape[-2:], bool))
    p = jax.nn.softmax(jnp.where(visible, logits, -jnp.inf), axis=-1)
    o = jnp.einsum("bhqk,bhkd->bhqd", p.astype(v.dtype), v, preferred_element_type=jnp.float32)
    return o.astype(q.dtype)


def _flash_kernel(q_ref, k_ref, v_ref, o_ref, m_ref, l_ref, acc_ref, *, scale):
    # q_ref/o_ref: [tile, d]; k_ref/v_ref: [n_tiles, tile, d]; m/l: [tile, 128]; acc: [tile, d] (f32).
    bq = q_ref.shape[0]
    bk = k_ref.shape[1]
    lane_reps = bk // _LANES
    lm_shape = m_ref.shape
    i = pl.program_id(1)  # query block == index of its diagonal key tile

    def logits(j):
        s = lax.dot_general(q_ref[...], k_ref[j], _TRANS_B, preferred_element_type=jnp.float32)
        return s * scale  # [bq, bk], float32

    def weighted_values(p, j):
        v = v_ref[j]
        return lax.dot_general(p.astype(v.dtype), v, (((1,), (0,)), ((), ())),
                               preferred_element_type=jnp.float32)  # [bq, d], float32

    # Diagonal tile first: rows and columns share the block offset, so the mask is a constant triangle,
    # and every row sees at least its own key, which makes the running max finite from the start.
    row_ids = lax.broadcasted_iota(jnp.int32, (bq, bk), 0)
    col_ids = lax.broadcasted_iota(jnp.int32, (bq, bk), 1)
    s = logits(i) + jnp.where(col_ids <= row_ids, 0.0, _MASK_VALUE)
    m_next = jnp.broadcast_to(jnp.max(s, axis=1)[:, None], lm_shape)  # [bq, 128]
    p = jnp.exp(s - jnp.tile(m_next, (1, lane_reps)))
    l_ref[...] = jnp.broadcast_to(jnp.sum(p, axis=1)[:, None], lm_shape)
    m_ref[...] = m_next
    acc_ref[...] = weighted_values(p, i)

    # Tiles strictly below the diagonal: fully visible, online-softmax update.
    def below_diagonal(j, carry):
        m_prev = m_ref[...]
        s = logits(j)
        m_curr = jnp.max(s, axis=1)[:, None]  # [bq, 1]
        m_next = jnp.maximum(m_prev, m_curr)  # [bq, 128]
        p = jnp.exp(s - jnp.tile(m_next, (1, lane_reps)))
        alpha = jnp.exp(m_prev - m_next)
        l_ref[...] = alpha * l_ref[...] + jnp.sum(p, axis=1)[:, None]
        m_ref[...] = m_next
        acc_ref[...] = alpha * acc_ref[...] + weighted_values(p, j)
        return carry

    lax.fori_loop(0, i, below_diagonal, None)

    o_ref[...] = (acc_ref[...] / l_ref[...]).astype(o_ref.dtype)


def _flash_attention(q, k, v, tile):
    b, h, s, d = q.shape
    n = s // tile
    bh = b * h
    q3 = q.reshape(bh, s, d)
    k4 = k.reshape(bh, n, tile, d)
    v4 = v.reshape(bh, n, tile, d)
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    o = pl.pallas_call(
        functools.partial(_flash_kernel, scale=d ** -0.5),
        grid=(bh, n),
        in_specs=[
            pl.BlockSpec((None, tile, d), lambda g, i: (g, i, 0)),
            pl.BlockSpec((None, n, tile, d), lambda g, i: (g, 0, 0, 0)),
            pl.BlockSpec((None, n, tile, d), lambda g, i: (g, 0, 0, 0)),
        ],
        out_specs=pl.BlockSpec((None, tile, d), lambda g, i: (g, i, 0)),
        out_shape=jax.ShapeDtypeStruct((bh, s, d), q.dtype),
        scratch_shapes=[
            pltpu.VMEM((tile, _LANES), jnp.float32),
            pltpu.VMEM((tile, _LANES), jnp.float32),
            pltpu.VMEM((tile, d), jnp.float32),
        ],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary", "arbitrary"),
                                             vmem_limit_bytes=_VMEM_LIMIT),
        name="causal_flash_attention_fwd",
        **kwargs,
    )(q3, k4, v4)
    return o.reshape(b, h, s, d)


def run(q, k, v):
    s, d = q.shape[2], q.shape[3]
    if s >= _KERNEL_MIN_SEQ and s % _TILE == 0 and d == _LANES:
        return _flash_attention(q, k, v, _TILE)
    return _xla_attention(q, k, v)

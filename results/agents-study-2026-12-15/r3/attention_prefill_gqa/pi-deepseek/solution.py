"""Causal grouped-query prefill attention as a Pallas/TPU flash-attention kernel.

One program handles one (batch, kv head, query block) triple.  All query heads
that share a kv head are stacked along the row dimension of a single tile, so a
K/V block is loaded once per group instead of once per query head and both
matmuls run with 128*group rows.  The KV loop is software pipelined (double
buffered) and the causal mask is only applied to the diagonal block.

q/out are viewed as [B, T/BM, BM, H*D] and k/v as [B, T, Hkv*D] (pure reshapes,
no copies) so that every DMA block keeps head_dim as the minor axis.
"""

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

SCALE = 128.0 ** -0.5
LOG2E = 1.4426950408889634
NEG = -1.0e30          # finite "masked out" score; exp2 of it underflows to 0
LANES = 128            # vector tile width
BM = 128               # query rows per program
BK = 128               # key rows per iteration


def _plain(q, k, v):
    """Fallback: plain JAX causal GQA (non-TPU backends and odd shapes)."""
    h = q.shape[2]
    groups = h // k.shape[2]
    qt = jnp.transpose(q, (2, 0, 1, 3))
    kt = jnp.transpose(k, (2, 0, 1, 3))
    vt = jnp.transpose(v, (2, 0, 1, 3))
    allowed = jnp.arange(q.shape[1])[:, None] >= jnp.arange(q.shape[1])[None, :]

    def one_head(idx):
        scores = jnp.einsum("btd,bsd->bts", qt[idx], kt[idx // groups],
                            preferred_element_type=jnp.float32)
        scores = scores.astype(jnp.bfloat16) * SCALE
        scores = jnp.where(allowed, scores, jnp.finfo(jnp.bfloat16).min)
        p = jax.nn.softmax(scores.astype(jnp.float32), axis=-1).astype(jnp.bfloat16)
        return jnp.einsum("bts,bsd->btd", p, vt[idx // groups],
                          preferred_element_type=jnp.float32).astype(jnp.bfloat16)

    out = jax.lax.map(one_head, jnp.arange(h))
    return jnp.transpose(out, (1, 2, 0, 3))


def _kernel(M, D, G):
    """Flash-attention body for one static tile shape."""

    def kernel(q_ref, k_ref, v_ref, o_ref, m_ref, l_ref, acc_ref):
        i = pl.program_id(0)      # query block
        kh = pl.program_id(1)     # kv head
        b = pl.program_id(2)      # batch

        q = q_ref[...].reshape(M, D)              # (1, 1, BM, G*D) -> (M, D)

        row = lax.broadcasted_iota(jnp.int32, (M, BK), 0) // G
        col = lax.broadcasted_iota(jnp.int32, (M, BK), 1)
        bias = jnp.where(col <= row, 0.0, NEG)    # triangular: only used on the diag

        m_ref[...] = jnp.full((M, LANES), NEG, jnp.float32)
        l_ref[...] = jnp.zeros((M, LANES), jnp.float32)
        acc_ref[...] = jnp.zeros((M, D), jnp.float32)

        n_kv = i + 1

        def kv_body(k_tile, v_tile):
            t = pl.program_id(0)
            kk = k_tile[0]                        # (1, BK, D) -> (BK, D)
            vv = v_tile[0]
            x = lax.dot_general(q, kk, (((1,), (1,)), ((), ())),
                                preferred_element_type=jnp.float32)
            # reference rounding point: bf16 scores, then bf16 scaling
            xs = (x.astype(jnp.bfloat16) * jnp.bfloat16(SCALE)).astype(jnp.float32)
            xs = xs + bias * (t == n_kv - 1).astype(jnp.float32)

            m_prev = m_ref[...]
            l_prev = l_ref[...]
            m_curr = jnp.max(xs, axis=1) * LOG2E
            m_next = jnp.maximum(m_prev, lax.broadcast_in_dim(m_curr, (M, LANES), (0,)))
            p = jnp.exp2(xs * LOG2E - m_next)      # (M, BK) fp32
            l_curr = lax.broadcast_in_dim(jnp.sum(p, axis=1), (M, LANES), (0,))
            alpha = jnp.exp2(m_prev - m_next)
            m_ref[...] = m_next
            l_ref[...] = l_curr + alpha * l_prev
            acc_ref[...] = acc_ref[...] * alpha + lax.dot_general(
                p.astype(jnp.bfloat16), vv, (((1,), (0,)), ((), ())),
                preferred_element_type=jnp.float32)

        pltpu.emit_pipeline(
            kv_body,
            grid=(n_kv,),
            in_specs=[
                pl.BlockSpec((1, BK, D), lambda t: (b, t, kh)),
                pl.BlockSpec((1, BK, D), lambda t: (b, t, kh)),
            ],
        )(k_ref, v_ref)

        out = (acc_ref[...] * jnp.reciprocal(l_ref[...])).astype(jnp.bfloat16)
        o_ref[...] = out.reshape(1, 1, BM, G * D)

    return kernel


def run(q, k, v):
    B, T, H, D = q.shape
    nhkv = k.shape[2]
    G = H // nhkv
    if jax.default_backend() != "tpu" or H % nhkv or D != 128 or T % BM:
        return _plain(q, k, v)
    M = BM * G
    nh = T // BM
    q4 = q.reshape(B, nh, BM, H * D)            # free views: no data movement
    k3 = k.reshape(B, T, nhkv * D)
    v3 = v.reshape(B, T, nhkv * D)

    def q_map(i, kh, b):
        return (b, i, 0, kh)                    # block indices, not offsets

    return pl.pallas_call(
        _kernel(M, D, G),
        grid=(nh, nhkv, B),
        in_specs=[
            pl.BlockSpec((1, 1, BM, G * D), q_map),
            # whole tensors live in HBM; the inner pipeline tiles them
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
        ],
        out_specs=pl.BlockSpec((1, 1, BM, G * D), q_map),
        out_shape=jax.ShapeDtypeStruct((B, nh, BM, H * D), q.dtype),
        scratch_shapes=[
            pltpu.VMEM((M, LANES), jnp.float32),   # m
            pltpu.VMEM((M, LANES), jnp.float32),   # l
            pltpu.VMEM((M, D), jnp.float32),       # acc
        ],
        interpret=None if jax.default_backend() == "tpu" else pltpu.InterpretParams(),
    )(q4, k3, v3).reshape(B, T, H, D)

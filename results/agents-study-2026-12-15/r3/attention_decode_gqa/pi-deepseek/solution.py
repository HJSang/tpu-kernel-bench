"""Decode GQA over a contiguous KV cache (TPU v7x).

One Pallas program per (batch request, KV head).  It loads the whole cache prefix of
that KV head for K and V once (one DMA chain each), forms the bf16 score tile for the
q_heads/kv_heads query heads that read this KV head, does an exact (single block)
softmax and the P @ V product with float32 accumulation.  The valid-prefix mask keeps
every cache slot at or past seq_lens[b] out of the scores, so the POISON tail can never
reach the result.
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

SCALE = 128.0 ** -0.5
NEG = -1.0e30
GP = 8  # query rows per program, padded to a full MXU row block


def _kernel(q_ref, k_ref, v_ref, len_ref, o_ref, *, G, CAP, D):
    b = pl.program_id(0)
    kv = pl.program_id(1)
    n = len_ref[0, 0, 0].astype(jnp.int32)

    q = q_ref[0, 0]            # (GP, D) bf16, rows >= G are zeros
    k = k_ref[0]               # (CAP, D) bf16
    v = v_ref[0]               # (CAP, D) bf16
    mask = jnp.arange(CAP, dtype=jnp.int32) < n

    # bf16 scaled scores, per the contract (two bf16 roundings).
    s = jnp.einsum("gd,td->gt", q, k, preferred_element_type=jnp.float32)
    s = jnp.where(mask[None, :], s, NEG)
    s = (s.astype(jnp.bfloat16).astype(jnp.float32) * SCALE).astype(
        jnp.bfloat16).astype(jnp.float32)

    m = jnp.max(s, axis=1)
    p = jnp.exp(s - m[:, None])
    l = jnp.sum(p, axis=1, dtype=jnp.float32)
    pb = p.astype(jnp.bfloat16)
    # p is exactly 0 on the masked columns, so the POISON rows of V (finite by
    # contract) cannot reach the result: 0 * 300 == 0 under f32 accumulation.
    acc = jnp.einsum("gt,td->gd", pb, v, preferred_element_type=jnp.float32)
    o_ref[0, 0] = (acc / l[:, None]).astype(o_ref.dtype)


def _pallas_attn(q, k_cache, v_cache, seq_lens):
    b, qh, d = q.shape
    cap, kvh = k_cache.shape[1], k_cache.shape[2]
    g = qh // kvh
    q_pad = jnp.zeros((b, kvh, GP, d), q.dtype).at[:, :, :g, :].set(
        q.reshape(b, kvh, g, d))
    # [B, cap, kv_heads, D] -> [B, cap, kv_heads * D] is a free reshape, and the
    # kv-head axis then becomes one 128-wide block index.
    k_flat = k_cache.reshape(b, cap, kvh * d)
    v_flat = v_cache.reshape(b, cap, kvh * d)
    out_pad = pl.pallas_call(
        functools.partial(_kernel, G=g, CAP=cap, D=d),
        out_shape=jax.ShapeDtypeStruct((b, kvh, GP, d), q.dtype),
        grid=(b, kvh),
        in_specs=[
            pl.BlockSpec((1, 1, GP, d), lambda i, j: (i, j, 0, 0)),
            pl.BlockSpec((1, cap, d), lambda i, j: (i, 0, j)),
            pl.BlockSpec((1, cap, d), lambda i, j: (i, 0, j)),
            pl.BlockSpec((1, 1, 1), lambda i, j: (i, 0, 0)),
        ],
        out_specs=pl.BlockSpec((1, 1, GP, d), lambda i, j: (i, j, 0, 0)),
        interpret=(None if jax.default_backend() == "tpu"
                   else pltpu.InterpretParams()),
    )(q_pad, k_flat, v_flat, seq_lens.reshape(b, 1, 1))
    return out_pad[:, :, :g, :].reshape(b, qh, d)


def _dense_attn(q, k_cache, v_cache, seq_lens):
    """Fallback: dense masked attention, full cache, same numerics contract."""
    b, qh, d = q.shape
    cap, kvh = k_cache.shape[1], k_cache.shape[2]
    g = qh // kvh
    qr = q.reshape(b, kvh, g, d)
    valid = jnp.arange(cap, dtype=jnp.int32)[None, :] < seq_lens[:, None]
    s = jnp.einsum("bkgd,bnkd->bkgn", qr, k_cache,
                   preferred_element_type=jnp.float32)
    s = s.astype(jnp.bfloat16).astype(jnp.float32) * SCALE
    s = jnp.where(valid[:, None, None, :],
                  s.astype(jnp.bfloat16).astype(jnp.float32),
                  jnp.finfo(jnp.float32).min)
    p = jax.nn.softmax(s, axis=-1).astype(jnp.bfloat16)
    o = jnp.einsum("bkgn,bnkd->bkgd", p, v_cache,
                   preferred_element_type=jnp.float32)
    return o.astype(jnp.bfloat16).reshape(b, qh, d)


def run(q, k_cache, v_cache, seq_lens):
    b, qh, d = q.shape
    cap, kvh = k_cache.shape[1], k_cache.shape[2]
    if (d == 128 and d == k_cache.shape[3] and qh % kvh == 0
            and 1 <= qh // kvh <= GP and cap % 8 == 0 and 128 <= cap <= 8192):
        return _pallas_attn(q, k_cache, v_cache, seq_lens)
    return _dense_attn(q, k_cache, v_cache, seq_lens)

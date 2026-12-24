"""Pallas TPU decode GQA: one pass over each request's valid cache prefix (flash-style online softmax).

Grid (batch, kv_block). Each step DMAs a (T, kv_heads, 128) K and V block straight from the 4-D cache.
Blocks past a request's last valid block map to that last block (no new DMA) and skip compute, so only
the valid prefix (rounded up to T) is ever read. Scores for all query heads come from one MXU matmul of a
block-diagonal query (heads, kv_heads*128) against the lane-concatenated K heads (T, kv_heads*128); P@V
uses the same concatenation and the block diagonal of the (heads, kv_heads*128) result is kept.
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

SCALE = 128.0 ** -0.5


def _kernel(lens_ref, q_ref, k_ref, v_ref, o_ref, qbd_ref, m_ref, l_ref, acc_ref, *, T, KH, G, D, mask_v):
    b = pl.program_id(0)
    j = pl.program_id(1)
    nj = pl.num_programs(1)
    length = lens_ref[b]
    H = KH * G

    @pl.when(j == 0)
    def _init():
        q = q_ref[...]  # (H, D) bf16
        qt = jnp.concatenate([q] * KH, axis=1)  # (H, KH*D)
        row_g = jax.lax.broadcasted_iota(jnp.int32, (H, KH * D), 0) // G
        col_g = jax.lax.broadcasted_iota(jnp.int32, (H, KH * D), 1) // D
        qbd_ref[...] = jnp.where(row_g == col_g, qt, jnp.zeros_like(qt))
        m_ref[...] = jnp.full(m_ref.shape, -jnp.inf, jnp.float32)
        l_ref[...] = jnp.zeros(l_ref.shape, jnp.float32)
        acc_ref[...] = jnp.zeros(acc_ref.shape, jnp.float32)

    @pl.when(j * T < length)
    def _step():
        kcat = jnp.concatenate([k_ref[:, g, :] for g in range(KH)], axis=1)  # (T, KH*D)
        vcat = jnp.concatenate([v_ref[:, g, :] for g in range(KH)], axis=1)
        s = jax.lax.dot_general(qbd_ref[...], kcat, (((1,), (1,)), ((), ())),
                                preferred_element_type=jnp.float32)  # (H, T)
        s = (s.astype(jnp.bfloat16).astype(jnp.float32) * jnp.float32(SCALE)).astype(jnp.bfloat16).astype(jnp.float32)
        pos = j * T + jax.lax.broadcasted_iota(jnp.int32, (H, T), 1)
        valid = pos < length
        s = jnp.where(valid, s, -jnp.inf)
        m_prev = m_ref[...]  # (H, 128)
        m_cur = jnp.max(s, axis=1, keepdims=True)
        m_new = jnp.maximum(m_prev, m_cur)
        alpha = jnp.exp(m_prev - m_new)
        p = jnp.exp(s - m_new[:, :1])
        l_ref[...] = alpha * l_ref[...] + jnp.sum(p, axis=1, keepdims=True)
        m_ref[...] = m_new
        if mask_v:
            vpos = j * T + jax.lax.broadcasted_iota(jnp.int32, vcat.shape, 0)
            vcat = jnp.where(vpos < length, vcat, jnp.zeros_like(vcat))
        pv = jnp.dot(p.astype(jnp.bfloat16), vcat, preferred_element_type=jnp.float32)  # (H, KH*D)
        alpha_full = jnp.concatenate([alpha] * (KH * D // 128), axis=1) if alpha.shape[1] != KH * D else alpha
        acc_ref[...] = alpha_full * acc_ref[...] + pv

    @pl.when(j == nj - 1)
    def _fin():
        acc = acc_ref[...]
        row_g = jax.lax.broadcasted_iota(jnp.int32, (H, D), 0) // G
        res = jnp.zeros((H, D), jnp.float32)
        for g in range(KH):
            res = jnp.where(row_g == g, acc[:, g * D:(g + 1) * D], res)
        l = l_ref[...]
        if D != l.shape[1]:
            l = l[:, :1]
        o_ref[...] = (res / l).astype(o_ref.dtype)


def run(q, k_cache, v_cache, seq_lens):
    B, H, D = q.shape
    _, cap, KH, _ = k_cache.shape
    G = H // KH
    T = 512 if cap >= 512 else cap
    nb = pl.cdiv(cap, T)
    mask_v = cap % T != 0

    def kv_map(b, j, lens):
        last = jnp.maximum(lens[b] - 1, 0) // T
        return (b, jnp.minimum(j, last), 0, 0)

    kernel = functools.partial(_kernel, T=T, KH=KH, G=G, D=D, mask_v=mask_v)
    interpret = None if jax.default_backend() == "tpu" else pltpu.InterpretParams()
    sq = pl.Squeezed()
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((B, H, D), q.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(B, nb),
            in_specs=[
                pl.BlockSpec((sq, H, D), lambda b, j, lens: (b, 0, 0)),
                pl.BlockSpec((sq, T, KH, D), kv_map),
                pl.BlockSpec((sq, T, KH, D), kv_map),
            ],
            out_specs=pl.BlockSpec((sq, H, D), lambda b, j, lens: (b, 0, 0)),
            scratch_shapes=[
                pltpu.VMEM((H, KH * D), q.dtype),
                pltpu.VMEM((H, 128), jnp.float32),
                pltpu.VMEM((H, 128), jnp.float32),
                pltpu.VMEM((H, KH * D), jnp.float32),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary", "arbitrary"),
            vmem_limit_bytes=48 * 1024 * 1024,
        ),
        interpret=interpret,
    )(seq_lens.astype(jnp.int32), q, k_cache, v_cache)

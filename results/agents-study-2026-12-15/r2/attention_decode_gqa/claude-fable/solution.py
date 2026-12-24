"""Grouped-query decode attention over a contiguous KV cache, as one Pallas TPU kernel.

The cache [batch, capacity, kv_heads, 128] is viewed (free reshape) as [batch, capacity, kv_heads*128],
so one cache row holds all KV heads side by side on lane-aligned 128-column groups. The query is
embedded block-diagonally: row h of `qbig` [q_heads, kv_heads*128] holds q[h] in the column group of
its KV head and zeros elsewhere. Then per cache block of C rows:

    s = qbig @ K_block^T          -> [q_heads, C]   exactly the per-head scores, no de-interleave
    o = p    @ V_block            -> [q_heads, kv_heads*128], column group h//groups is the answer

with a flash-style online softmax across blocks. seq_lens is a scalar-prefetch operand: blocks past
the valid prefix are neither computed (pl.when) nor fetched (their block index is clamped to the last
valid block, so the pipeline has nothing new to copy).
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

SCALE = 128.0 ** -0.5
LANES = 128
MASK_VALUE = -0.7 * 3.4028234663852886e38
TRANS_B_DIM_NUMBERS = (((1,), (1,)), ((), ()))


def _baseline(q, k_cache, v_cache, seq_lens):
    """Plain JAX path (the benchmark baseline), for shapes the kernel does not cover."""
    groups = q.shape[1] // k_cache.shape[2]

    def one_request(args):
        qb, kb, vb, length = args
        valid = jnp.arange(kb.shape[0]) < length

        def one_head(h):
            kh, vh = kb[:, h // groups, :], vb[:, h // groups, :]
            scores = jnp.dot(qb[h], kh.T, preferred_element_type=jnp.float32)
            scores = scores.astype(jnp.bfloat16) * SCALE
            scores = jnp.where(valid, scores, jnp.finfo(jnp.bfloat16).min)
            p = jax.nn.softmax(scores.astype(jnp.float32)).astype(jnp.bfloat16)
            return jnp.dot(p, vh, preferred_element_type=jnp.float32).astype(jnp.bfloat16)

        return jax.lax.map(one_head, jnp.arange(q.shape[1]))

    return jax.lax.map(one_request, (q, k_cache, v_cache, seq_lens))


def _kernel(len_ref, q_ref, k_ref, v_ref, o_ref, m_ref, l_ref, acc_ref, *, block, nblocks, heads,
            kv_heads):
    groups = heads // kv_heads
    b = pl.program_id(0)
    j = pl.program_id(1)
    length = len_ref[b]

    @pl.when(j == 0)
    def _init():
        m_ref[...] = jnp.full(m_ref.shape, -jnp.inf, jnp.float32)
        l_ref[...] = jnp.zeros(l_ref.shape, jnp.float32)
        acc_ref[...] = jnp.zeros(acc_ref.shape, jnp.float32)

    @pl.when(j * block < length)
    def _block():
        qb = q_ref[0]  # [heads, kv_heads*128] bf16, block diagonal
        kb = k_ref[0]  # [block, kv_heads*128] bf16
        s = jax.lax.dot_general(qb, kb, TRANS_B_DIM_NUMBERS,
                                preferred_element_type=jnp.float32)  # [heads, block]
        # Contract: bf16(q @ k^T), scaled, rounded to bf16 again; softmax in float32.
        s = s.astype(jnp.bfloat16).astype(jnp.float32) * SCALE
        s = s.astype(jnp.bfloat16).astype(jnp.float32)
        col = jax.lax.broadcasted_iota(jnp.int32, (heads, block), 1) + j * block
        s = jnp.where(col < length, s, MASK_VALUE)

        m_prev = m_ref[...]  # [heads, 128]
        l_prev = l_ref[...]
        m_curr = jnp.max(s, axis=1)[:, None]  # [heads, 1]
        m_next = jnp.maximum(m_prev, m_curr)  # [heads, 128]
        p = jnp.exp(s - jnp.tile(m_next, (1, block // LANES)))
        alpha = jnp.exp(m_prev - m_next)  # [heads, 128]
        l_ref[...] = jnp.sum(p, axis=1)[:, None] + alpha * l_prev
        m_ref[...] = m_next

        vb = v_ref[0]  # [block, kv_heads*128] bf16
        o = jax.lax.dot(p.astype(jnp.bfloat16), vb,
                        preferred_element_type=jnp.float32)  # [heads, kv_heads*128]
        acc_ref[...] = acc_ref[...] * jnp.tile(alpha, (1, kv_heads)) + o

    @pl.when(j == nblocks - 1)
    def _finish():
        l = l_ref[...]
        inv = jnp.where(l == 0.0, 1.0, 1.0 / l)  # [heads, 128]
        # Row h takes the column group of its KV head h // groups.
        row = jax.lax.broadcasted_iota(jnp.int32, (heads, LANES), 0)
        res = acc_ref[:, 0:LANES]
        for g in range(1, kv_heads):
            res = jnp.where(row >= g * groups, acc_ref[:, g * LANES:(g + 1) * LANES], res)
        o_ref[0] = (res * inv).astype(o_ref.dtype)


def _pick_block(capacity):
    for block in (512, 256, 128):
        if capacity % block == 0:
            return block
    return None


def run(q, k_cache, v_cache, seq_lens):
    batch, heads, dim = q.shape
    capacity, kv_heads = k_cache.shape[1], k_cache.shape[2]
    block = _pick_block(capacity)
    ok = (
        block is not None
        and dim == LANES
        and heads % kv_heads == 0
        and heads % 8 == 0
        and q.dtype == jnp.bfloat16
        and k_cache.dtype == jnp.bfloat16
        and v_cache.dtype == jnp.bfloat16
    )
    if not ok:
        return _baseline(q, k_cache, v_cache, seq_lens)

    groups = heads // kv_heads
    width = kv_heads * LANES
    nblocks = capacity // block

    # Block-diagonal query: [batch, heads, kv_heads*128].
    head_kv = jnp.arange(heads, dtype=jnp.int32) // groups
    diag = head_kv[:, None] == jnp.arange(kv_heads, dtype=jnp.int32)[None, :]  # [heads, kv_heads]
    qbig = jnp.where(diag[None, :, :, None], q[:, :, None, :], jnp.zeros((), q.dtype))
    qbig = qbig.reshape(batch, heads, width)

    k2 = k_cache.reshape(batch, capacity, width)
    v2 = v_cache.reshape(batch, capacity, width)
    lens = seq_lens.astype(jnp.int32)

    def q_map(b, j, len_ref):
        del j, len_ref
        return b, 0, 0

    def kv_map(b, j, len_ref):
        last = jax.lax.div(jnp.maximum(len_ref[b] - 1, 0), jnp.int32(block))
        return b, jnp.minimum(j, last), 0

    interpret = pltpu.InterpretParams() if jax.default_backend() != "tpu" else False
    return pl.pallas_call(
        functools.partial(_kernel, block=block, nblocks=nblocks, heads=heads, kv_heads=kv_heads),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(batch, nblocks),
            in_specs=[
                pl.BlockSpec((1, heads, width), q_map),
                pl.BlockSpec((1, block, width), kv_map),
                pl.BlockSpec((1, block, width), kv_map),
            ],
            out_specs=pl.BlockSpec((1, heads, LANES), q_map),
            scratch_shapes=[
                pltpu.VMEM((heads, LANES), jnp.float32),
                pltpu.VMEM((heads, LANES), jnp.float32),
                pltpu.VMEM((heads, width), jnp.float32),
            ],
        ),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary", "arbitrary")),
        out_shape=jax.ShapeDtypeStruct((batch, heads, LANES), q.dtype),
        interpret=interpret,
        name="decode_gqa",
    )(lens, qbig, k2, v2)

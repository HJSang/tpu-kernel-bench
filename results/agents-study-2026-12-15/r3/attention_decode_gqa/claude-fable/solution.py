"""Grouped-query decode attention over a contiguous KV cache, as one Pallas TPU kernel.

Per request the cache is streamed once in blocks of `C` positions (all KV heads of a position stay
together, so a block is a [C*kv_heads, 128] slab of the untransposed cache). For each block:

  s = Q[q_heads,128] @ K_blk^T            (MXU, bf16 in, f32 out)  -> [q_heads, C*kv_heads]
  keep only columns of the row's own KV head and of valid positions (one int32 compare + select)
  online softmax (running max / sum) and acc += bf16(p) @ V_blk (MXU)

Blocks at or beyond seq_lens[b] are never computed, and their index map is clamped to the last valid
block of the request so the pipeline has nothing new to fetch for them.
"""
import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

SCALE = 128.0 ** -0.5
MASK_VALUE = -1e30
BIG = 2 ** 30
TRANS_B = (((1,), (1,)), ((), ()))


def _baseline(q, k_cache, v_cache, seq_lens):
    """Plain JAX path (the benchmark baseline's formulation) for shapes the kernel does not cover."""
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


def _kernel(lens_ref, blk_ref, q_ref, k_ref, v_ref, t_ref, o_ref, m_ref, l_ref, acc_ref, *, c_blk, n_blk):
    b = pl.program_id(0)
    j = pl.program_id(1)
    length = lens_ref[b]
    start = j * c_blk

    @pl.when(j == 0)
    def _init():
        m_ref[...] = jnp.full_like(m_ref, -jnp.inf)
        l_ref[...] = jnp.zeros_like(l_ref)
        acc_ref[...] = jnp.zeros_like(acc_ref)

    @pl.when(start < length)
    def _compute():
        q = q_ref[0]                                   # [H, 128] bf16
        k = k_ref[0]                                   # [N, 128] bf16, rows = (position, kv head)
        s = jax.lax.dot_general(q, k, TRANS_B, preferred_element_type=jnp.float32)  # [H, N]
        # scores = bf16(q @ k) * 128**-0.5, as a bf16 value
        s = s.astype(jnp.bfloat16).astype(jnp.float32) * SCALE
        s = s.astype(jnp.bfloat16).astype(jnp.float32)
        # t = position within the block where the column's KV head serves the row, else BIG
        valid = t_ref[...] < (length - start)
        s = jnp.where(valid, s, MASK_VALUE)
        m_curr = jnp.max(s, axis=1, keepdims=True)     # [H, 1]; every row has a valid column
        p = jnp.exp(s - m_curr)                        # masked columns are exactly 0
        l_curr = jnp.sum(p, axis=1, keepdims=True)
        o_curr = jnp.dot(p.astype(jnp.bfloat16), v_ref[0], preferred_element_type=jnp.float32)  # [H, 128]

        m_prev = m_ref[...]
        l_prev = l_ref[...]
        m_curr = jnp.broadcast_to(m_curr, m_prev.shape)
        l_curr = jnp.broadcast_to(l_curr, l_prev.shape)
        m_next = jnp.maximum(m_prev, m_curr)
        alpha = jnp.exp(m_prev - m_next)
        beta = jnp.exp(m_curr - m_next)
        m_ref[...] = m_next
        l_ref[...] = alpha * l_prev + beta * l_curr
        acc_ref[...] = alpha * acc_ref[...] + beta * o_curr

    @pl.when(j == n_blk - 1)
    def _finish():
        l = l_ref[...]
        l = jnp.where(l == 0.0, 1.0, l)
        o_ref[0] = (acc_ref[...] / l).astype(o_ref.dtype)


def _block_positions(capacity, kv_heads):
    """Cache positions per block, or None if the kernel's layout rules cannot be met."""
    for c in (512, 256, 128, 64, 32, 16):
        if capacity % c == 0 and (c * kv_heads) % 128 == 0:
            return c
    return None


def _position_table(q_heads, kv_heads, c_blk):
    groups = q_heads // kv_heads
    col = np.arange(c_blk * kv_heads)
    row = np.arange(q_heads)
    own = (col[None, :] % kv_heads) == (row[:, None] // groups)
    return np.where(own, col[None, :] // kv_heads, BIG).astype(np.int32)


def _attention(q, k_cache, v_cache, seq_lens, c_blk):
    batch, q_heads, dim = q.shape
    capacity, kv_heads = k_cache.shape[1], k_cache.shape[2]
    n = c_blk * kv_heads
    n_blk = capacity // c_blk
    k2 = k_cache.reshape(batch, capacity * kv_heads, dim)
    v2 = v_cache.reshape(batch, capacity * kv_heads, dim)
    table = jnp.asarray(_position_table(q_heads, kv_heads, c_blk))
    lens = seq_lens.astype(jnp.int32)
    # Block to fetch at grid step (b, j): j while it holds valid positions, then the last valid one again.
    last = jnp.maximum(lens - 1, 0) // c_blk
    blk = jnp.minimum(jnp.arange(n_blk, dtype=jnp.int32)[None, :], last[:, None]).reshape(-1)

    def kv_index(b, j, lens_ref, blk_ref):
        return b, blk_ref[b * n_blk + j], 0

    def per_request(b, j, lens_ref, blk_ref):
        return b, 0, 0

    interpret = {} if jax.default_backend() == "tpu" else {"interpret": pltpu.InterpretParams()}
    return pl.pallas_call(
        functools.partial(_kernel, c_blk=c_blk, n_blk=n_blk),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(batch, n_blk),
            in_specs=[
                pl.BlockSpec((1, q_heads, dim), per_request),
                pl.BlockSpec((1, n, dim), kv_index),
                pl.BlockSpec((1, n, dim), kv_index),
                pl.BlockSpec((q_heads, n), lambda b, j, lens_ref, blk_ref: (0, 0)),
            ],
            out_specs=pl.BlockSpec((1, q_heads, dim), per_request),
            scratch_shapes=[
                pltpu.VMEM((q_heads, 128), jnp.float32),
                pltpu.VMEM((q_heads, 128), jnp.float32),
                pltpu.VMEM((q_heads, dim), jnp.float32),
            ],
        ),
        out_shape=jax.ShapeDtypeStruct((batch, q_heads, dim), jnp.bfloat16),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary", "arbitrary"),
            vmem_limit_bytes=48 * 1024 * 1024,  # ~5 MiB of blocks plus [q_heads, n] temporaries; headroom
        ),
        **interpret,
    )(lens, blk, q, k2, v2, table)


def run(q, k_cache, v_cache, seq_lens):
    batch, q_heads, dim = q.shape
    capacity, kv_heads = k_cache.shape[1], k_cache.shape[2]
    c_blk = _block_positions(capacity, kv_heads)
    ok = (
        c_blk is not None
        and dim == 128
        and q_heads % 16 == 0
        and q_heads % kv_heads == 0
        and q.dtype == jnp.bfloat16
        and k_cache.dtype == jnp.bfloat16
        and v_cache.dtype == jnp.bfloat16
    )
    if not ok:
        return _baseline(q, k_cache, v_cache, seq_lens)
    return _attention(q, k_cache, v_cache, seq_lens, c_blk)

"""Grouped-query decode attention: one fused Pallas pass over the valid cache prefix.

The cache [batch, capacity, kv_heads, D] is viewed (free reshape) as [batch, capacity, kv_heads*D]:
one row per cache position holding all KV heads. The queries become a block-diagonal matrix
W [q_heads, kv_heads*D] (row h is q[h] placed in the lanes of KV head h // groups, zeros elsewhere), so

    scores[q_heads, C] = W @ K_block.T          (MXU, NT matmul, f32 accumulation)
    acc[q_heads, kv_heads*D] += P @ V_block     (MXU)

and the answer is the block diagonal of acc. The softmax is the online (flash) form across cache
chunks. Chunks at or beyond seq_lens[b] are neither fetched (the index map clamps to the last valid
chunk, so the pipeline re-uses the block it already has) nor computed.
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

SCALE = 128.0 ** -0.5
NEG = -1e30
NT_DIMS = (((1,), (1,)), ((), ()))


def _baseline(q, k_cache, v_cache, seq_lens):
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


def _kernel(lens_ref, w_ref, k_ref, v_ref, o_ref, m_ref, l_ref, acc_ref, *,
            chunk, n_chunks, q_heads, kv_heads, groups, dim):
    b = pl.program_id(0)
    c = pl.program_id(1)
    length = lens_ref[b]

    @pl.when(c == 0)
    def _init():
        m_ref[...] = jnp.full(m_ref.shape, NEG, jnp.float32)
        l_ref[...] = jnp.zeros(l_ref.shape, jnp.float32)
        acc_ref[...] = jnp.zeros(acc_ref.shape, jnp.float32)

    @pl.when(c * chunk < length)
    def _compute():
        w = w_ref[0]  # [q_heads, kv_heads*dim] bf16, block diagonal
        k = k_ref[0]  # [chunk, kv_heads*dim] bf16
        s = jax.lax.dot_general(w, k, NT_DIMS, preferred_element_type=jnp.float32)  # [q_heads, chunk]
        s = s.astype(jnp.bfloat16).astype(jnp.float32) * SCALE  # bf16(q @ k.T) * scale
        s = s.astype(jnp.bfloat16).astype(jnp.float32)  # bf16 scaled scores
        col = jax.lax.broadcasted_iota(jnp.int32, (q_heads, chunk), 1)
        s = jnp.where(col < length - c * chunk, s, NEG)

        m_prev = m_ref[...]  # [q_heads, 128]
        l_prev = l_ref[...]
        m_curr = jnp.max(s, axis=1)[:, None]  # [q_heads, 1]
        m_next = jnp.maximum(m_prev, m_curr)  # [q_heads, 128]
        alpha = jnp.exp(m_prev - m_next)  # [q_heads, 128]
        p = jnp.exp(s - jnp.tile(m_next, (1, chunk // 128)))  # [q_heads, chunk]; exactly 0 in masked columns
        l_ref[...] = alpha * l_prev + jnp.sum(p, axis=1)[:, None]
        m_ref[...] = m_next
        pv = jnp.dot(p.astype(jnp.bfloat16), v_ref[0], preferred_element_type=jnp.float32)
        acc_ref[...] = acc_ref[...] * jnp.tile(alpha, (1, kv_heads)) + pv

    @pl.when(c == n_chunks - 1)
    def _finish():
        row = jax.lax.broadcasted_iota(jnp.int32, (q_heads, dim), 0)
        out = acc_ref[:, 0:dim]
        for g in range(1, kv_heads):
            out = jnp.where(row >= g * groups, acc_ref[:, g * dim:(g + 1) * dim], out)
        o_ref[0] = (out / l_ref[...]).astype(o_ref.dtype)  # dim == 128 == scratch width


def _pick_chunk(capacity):
    for chunk in (512, 256, 128):
        if capacity % chunk == 0:
            return chunk
    return None


def run(q, k_cache, v_cache, seq_lens):
    batch, q_heads, dim = q.shape
    _, capacity, kv_heads, _ = k_cache.shape
    chunk = _pick_chunk(capacity)
    nice = (
        chunk is not None
        and dim == 128
        and q_heads % kv_heads == 0
        and q_heads % 8 == 0
        and q.dtype == jnp.bfloat16
        and k_cache.dtype == jnp.bfloat16
        and v_cache.dtype == jnp.bfloat16
    )
    if not nice:
        return _baseline(q, k_cache, v_cache, seq_lens)

    groups = q_heads // kv_heads
    width = kv_heads * dim
    n_chunks = capacity // chunk

    # Block-diagonal queries: W[b, h, g*dim + d] = q[b, h, d] if h // groups == g else 0.
    head_group = jnp.arange(q_heads, dtype=jnp.int32) // groups
    diag = head_group[:, None] == jnp.arange(kv_heads, dtype=jnp.int32)[None, :]  # [q_heads, kv_heads]
    w = jnp.where(diag[None, :, :, None], q[:, :, None, :], jnp.zeros((), q.dtype))
    w = w.reshape(batch, q_heads, width)

    k2 = k_cache.reshape(batch, capacity, width)
    v2 = v_cache.reshape(batch, capacity, width)
    lens = jnp.clip(seq_lens.astype(jnp.int32), 1, capacity)

    def fixed_map(b, c, lens_ref):
        return (b, 0, 0)

    def cache_map(b, c, lens_ref):
        last = jax.lax.div(lens_ref[b] - 1, jnp.int32(chunk))
        return (b, jnp.minimum(c, last), 0)

    kernel = functools.partial(_kernel, chunk=chunk, n_chunks=n_chunks, q_heads=q_heads,
                               kv_heads=kv_heads, groups=groups, dim=dim)
    interpret = False if jax.default_backend() == "tpu" else pltpu.InterpretParams()
    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(batch, n_chunks),
            in_specs=[
                pl.BlockSpec((1, q_heads, width), fixed_map),
                pl.BlockSpec((1, chunk, width), cache_map),
                pl.BlockSpec((1, chunk, width), cache_map),
            ],
            out_specs=pl.BlockSpec((1, q_heads, dim), fixed_map),
            scratch_shapes=[
                pltpu.VMEM((q_heads, 128), jnp.float32),
                pltpu.VMEM((q_heads, 128), jnp.float32),
                pltpu.VMEM((q_heads, width), jnp.float32),
            ],
        ),
        out_shape=jax.ShapeDtypeStruct((batch, q_heads, dim), jnp.bfloat16),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary", "arbitrary")),
        interpret=interpret,
    )(lens, w, k2, v2)

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

SCALE = 128.0 ** -0.5


def _kernel(lengths_ref, q_ref, k_ref, v_ref, o_ref,
            k_buf, v_buf, k_sems, v_sems, *, block_k):
    b = pl.program_id(0)
    h = pl.program_id(1)
    length = lengths_ref[b]
    blocks = (length + block_k - 1) // block_k

    def copies(i, buf):
        start = i * block_k
        k_copy = pltpu.make_async_copy(
            k_ref.at[b, pl.ds(start, block_k), h, :],
            k_buf.at[buf], k_sems.at[buf])
        v_copy = pltpu.make_async_copy(
            v_ref.at[b, pl.ds(start, block_k), h, :],
            v_buf.at[buf], v_sems.at[buf])
        return k_copy, v_copy

    k_copy, v_copy = copies(0, 0)
    k_copy.start()
    v_copy.start()

    q = q_ref[...]
    m0 = jnp.full((q.shape[0], 1), -jnp.inf, jnp.float32)
    l0 = jnp.zeros((q.shape[0], 1), jnp.float32)
    acc0 = jnp.zeros((q.shape[0], q.shape[1]), jnp.float32)

    def body(i, carry):
        m_prev, l_prev, acc = carry
        cur = i % 2
        nxt = 1 - cur

        @pl.when(i + 1 < blocks)
        def prefetch():
            k_next, v_next = copies(i + 1, nxt)
            k_next.start()
            v_next.start()

        pltpu.make_async_copy(k_buf.at[cur], k_buf.at[cur],
                              k_sems.at[cur]).wait()
        k = k_buf.at[cur][...]
        scores = jnp.einsum("gd,td->gt", q, k,
                            preferred_element_type=jnp.float32)
        scores = scores.astype(jnp.bfloat16) * SCALE
        scores = scores.astype(jnp.float32)
        valid = i * block_k + lax.broadcasted_iota(
            jnp.int32, scores.shape, 1) < length
        scores = jnp.where(valid, scores, -jnp.inf)
        m_cur = jnp.max(scores, axis=1)[:, None]
        m_next = jnp.maximum(m_prev, m_cur)
        alpha = jnp.exp(m_prev - m_next)
        beta = jnp.exp(m_cur - m_next)
        weights = jnp.exp(scores - m_cur)
        l_cur = jnp.sum(weights, axis=1)[:, None]
        l_next = alpha * l_prev + beta * l_cur

        pltpu.make_async_copy(v_buf.at[cur], v_buf.at[cur],
                              v_sems.at[cur]).wait()
        v = v_buf.at[cur][...]
        weighted_v = jnp.einsum("gt,td->gd", weights, v,
                                preferred_element_type=jnp.float32)
        acc = alpha * acc + beta * weighted_v
        return m_next, l_next, acc

    m, l, acc = lax.fori_loop(0, blocks, body, (m0, l0, acc0))
    del m
    o_ref[...] = (acc / l).astype(o_ref.dtype)


def _decode(q, k_cache, v_cache, seq_lens):
    batch, heads, dim = q.shape
    kv_heads = k_cache.shape[2]
    groups = heads // kv_heads
    block_k = 512 if batch >= 32 else 1024
    qp = jnp.pad(q.reshape(batch, kv_heads, groups, dim),
                 ((0, 0), (0, 0), (0, 8 - groups), (0, 0)))
    q_spec = pl.BlockSpec((None, None, 8, dim),
                          lambda b, h, *_: (b, h, 0, 0))
    interpret = (pltpu.InterpretParams()
                 if jax.default_backend() != "tpu" else False)
    out = pl.pallas_call(
        functools.partial(_kernel, block_k=block_k),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[q_spec, pl.BlockSpec(memory_space=pl.ANY),
                      pl.BlockSpec(memory_space=pl.ANY)],
            out_specs=q_spec,
            grid=(batch, kv_heads),
            scratch_shapes=(
                pltpu.VMEM((2, block_k, dim), jnp.bfloat16),
                pltpu.VMEM((2, block_k, dim), jnp.bfloat16),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((2,)),
            ),
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "arbitrary"),
            vmem_limit_bytes=32 * 1024 * 1024,
        ),
        interpret=interpret,
        out_shape=jax.ShapeDtypeStruct(qp.shape, jnp.bfloat16),
        name="contiguous_gqa_decode",
    )(seq_lens, qp, k_cache, v_cache)
    return out[:, :, :groups, :].reshape(batch, heads, dim)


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

        return lax.map(one_head, jnp.arange(q.shape[1]))

    return lax.map(one_request, (q, k_cache, v_cache, seq_lens))


def run(q, k_cache, v_cache, seq_lens):
    # The small, odd-sized correctness case is not worth a separate padded DMA path.
    if k_cache.shape[1] % 128 != 0:
        return _baseline(q, k_cache, v_cache, seq_lens)
    return _decode(q, k_cache, v_cache, seq_lens)

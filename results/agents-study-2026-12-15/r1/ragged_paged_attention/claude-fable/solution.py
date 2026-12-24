"""Ragged paged attention for TPU v7x: one Pallas kernel invocation, a loop over sequences.

Per sequence only the pages that hold its kv_len tokens are DMA'd (the next sequence's pages are in
flight while the current one is computed), and the attention runs on kv chunks of 256 tokens with
exactly the query rows the sequence has (8 rows for a decode token), instead of a fixed
32-token x whole-cache block per sequence.
"""
import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

MASK_VALUE = -0.7 * float(np.finfo(np.float32).max)
KV_CHUNK = 256  # kv tokens per attention step
SMALL_Q_BLOCK = 2  # query tokens per step for decode sequences (one or two queries)
BIG_Q_BLOCK = 32  # query tokens per step for multi-query sequences


def _is_pow2(x):
    return x > 0 and (x & (x - 1)) == 0


def _kernel(
    # scalar prefetch
    kv_lens_ref,  # [S]
    page_indices_ref,  # [S, P]
    cu_q_lens_ref,  # [S + 1]
    # inputs / output
    q_ref,  # [T, HQ, D] bf16 (VMEM, whole array)
    kv_hbm_ref,  # [total_pages, page_size, CH, D] bf16 (HBM)
    o_ref,  # [T, HQ, D] bf16 (VMEM, whole array)
    # scratch
    kv_bufs,  # [2, NC, CP, page_size, CH, D] bf16
    sems,  # DMA semaphores [2]
    out_ref,  # [T, HQ, D] f32
    *state_refs,  # (m, l, acc) per query-block size
    q_blocks,
    sm_scale,
    emulate_views,
):
    num_tokens, num_q_heads, head_dim = q_ref.shape
    num_seqs, pages_per_seq = page_indices_ref.shape
    _, _, pages_per_chunk, page_size, num_comb, _ = kv_bufs.shape
    num_kv_heads = num_comb // 2
    group = num_q_heads // num_kv_heads
    kv_chunk = pages_per_chunk * page_size

    def for_each_page(seq, buf, start):
        n_pages = jnp.minimum(pages_per_seq, pl.cdiv(kv_lens_ref[seq], page_size))

        def body(i):
            hi = lax.div(i, pages_per_chunk)
            lo = i - hi * pages_per_chunk
            copy = pltpu.make_async_copy(
                kv_hbm_ref.at[page_indices_ref[seq, i]],
                kv_bufs.at[buf, hi, lo],
                sems.at[buf],
            )
            if start:
                copy.start()
            else:
                copy.wait()
            return i + 1

        lax.while_loop(lambda i: i < n_pages, body, 0)

    def attend(qb, m_ref, l_ref, acc_ref, buf, kv_len, q_start, q_end):
        """All queries of one sequence, `qb` tokens (qb * num_q_heads rows) per step."""
        rows = qb * num_q_heads
        q_len = q_end - q_start
        num_kv_chunks = pl.cdiv(kv_len, kv_chunk)

        def q_body(j):
            t0 = q_start + j * qb
            if qb > 1:
                t0 = jnp.minimum(t0, num_tokens - qb)

            m_ref[...] = jnp.full(m_ref.shape, -jnp.inf, jnp.float32)
            l_ref[...] = jnp.zeros(l_ref.shape, jnp.float32)
            acc_ref[...] = jnp.zeros(acc_ref.shape, jnp.float32)

            def kv_body(c):
                # Only scalars cross into this loop body; vectors are (re)built here.
                kv_start = c * kv_chunk
                row_kc = lax.broadcasted_iota(jnp.int32, (rows, kv_chunk), 0)
                col_kc = lax.broadcasted_iota(jnp.int32, (rows, kv_chunk), 1)
                kv_row = lax.broadcasted_iota(jnp.int32, (kv_chunk, head_dim), 0)
                row_d = lax.broadcasted_iota(jnp.int32, (rows, head_dim), 0)
                # head_kc[h]: the row's query head belongs to a kv head <= h.
                head_kc = [
                    (row_kc & (num_q_heads - 1)) < (h + 1) * group for h in range(num_kv_heads - 1)
                ]
                head_d = [
                    (row_d & (num_q_heads - 1)) < (h + 1) * group for h in range(num_kv_heads - 1)
                ]
                q = q_ref[pl.ds(t0, qb)].reshape(rows, head_dim)
                # Key position of each row's query; rows of other sequences are computed but never
                # stored.
                q_pos = kv_len - q_len - q_start + t0
                if qb > 1:
                    q_pos = q_pos + row_kc // num_q_heads
                # K and V rows are interleaved; as uint32 each word holds a K (low half) and its V.
                if emulate_views:
                    # The CPU interpreter has no reshaped/bitcast ref views: build the same words
                    # from loaded values.
                    x = kv_bufs[buf, c].reshape(kv_chunk, num_comb, head_dim)
                    x = lax.bitcast_convert_type(x, jnp.uint16).astype(jnp.uint32)
                else:
                    b_ref = (
                        kv_bufs.at[buf, c]
                        .reshape(pages_per_chunk * page_size * num_comb, head_dim)
                        .bitcast(jnp.uint32)
                    )
                kv_valid = kv_row < kv_len - kv_start
                qk = None
                vs = []
                for h in reversed(range(num_kv_heads)):
                    if emulate_views:
                        b = x[:, 2 * h, :] | (x[:, 2 * h + 1, :] << 16)
                    else:
                        b = b_ref[h :: num_comb // 2, :]
                    k = pltpu.bitcast(b << 16, jnp.float32).astype(jnp.bfloat16)
                    v = pltpu.bitcast(b & jnp.uint32(0xFFFF0000), jnp.float32)
                    # Unfetched or unused cache rows must not reach the output (0 * NaN).
                    v = jnp.where(kv_valid, v, 0.0).astype(jnp.bfloat16)
                    qk_h = jnp.einsum("nd,md->nm", q, k, preferred_element_type=jnp.float32)
                    qk = qk_h if qk is None else jnp.where(head_kc[h], qk_h, qk)
                    vs.append((h, v))
                qk = jnp.where(kv_start + col_kc > q_pos, MASK_VALUE, qk * sm_scale)
                m_curr = jnp.max(qk, axis=1, keepdims=True)
                s = jnp.exp(qk - m_curr)
                l_curr = jnp.sum(s, axis=1, keepdims=True)
                qkv = None
                for h, v in vs:
                    o_h = jnp.dot(s, v, preferred_element_type=jnp.float32)
                    qkv = o_h if qkv is None else jnp.where(head_d[h], o_h, qkv)

                m_prev = m_ref[...]
                m_curr = jnp.broadcast_to(m_curr, m_prev.shape)
                l_curr = jnp.broadcast_to(l_curr, m_prev.shape)
                m_next = jnp.maximum(m_prev, m_curr)
                alpha = jnp.exp(m_prev - m_next)
                beta = jnp.exp(m_curr - m_next)
                m_ref[...] = m_next
                l_ref[...] = alpha * l_ref[...] + beta * l_curr
                acc_ref[...] = alpha * acc_ref[...] + beta * qkv
                return c + 1

            lax.while_loop(lambda c: c < num_kv_chunks, kv_body, 0)

            out = acc_ref[...] / l_ref[...]
            if qb > 1:
                # Keep the rows of tokens that are not this sequence's.
                tok = lax.broadcasted_iota(jnp.int32, out.shape, 0) // num_q_heads
                mine = jnp.logical_and(tok >= q_start - t0, tok < q_end - t0)
                out = jnp.where(mine, out, out_ref[pl.ds(t0, qb)].reshape(out.shape))
            out_ref[pl.ds(t0, qb)] = out.reshape(qb, num_q_heads, head_dim)
            return j + 1

        lax.while_loop(lambda j: j * qb < q_len, q_body, 0)

    for_each_page(0, 0, start=True)
    out_ref[...] = jnp.zeros(out_ref.shape, jnp.float32)

    def seq_body(carry):
        seq, buf = carry
        next_buf = 1 - buf

        @pl.when(seq + 1 < num_seqs)
        def _():
            for_each_page(seq + 1, next_buf, start=True)

        for_each_page(seq, buf, start=False)
        kv_len = kv_lens_ref[seq]
        q_start = cu_q_lens_ref[seq]
        q_end = cu_q_lens_ref[seq + 1]
        if len(q_blocks) == 1:
            attend(q_blocks[0], *state_refs, buf, kv_len, q_start, q_end)
        else:
            small, big = q_blocks
            q_len = q_end - q_start

            @pl.when(q_len <= small)
            def _():
                attend(small, *state_refs[:3], buf, kv_len, q_start, q_end)

            @pl.when(q_len > small)
            def _():
                attend(big, *state_refs[3:], buf, kv_len, q_start, q_end)

        return seq + 1, next_buf

    lax.while_loop(lambda carry: carry[0] < num_seqs, seq_body, (0, 0))
    o_ref[...] = out_ref[...].astype(o_ref.dtype)


def _pallas_plan(q, kv_pages, page_indices):
    """Static kernel parameters, or None where the shapes do not fit the kernel's aligned layouts."""
    num_tokens, num_q_heads, head_dim = q.shape
    _, page_size, num_comb, _ = kv_pages.shape
    num_seqs, pages_per_seq = page_indices.shape
    if num_comb % 2 or num_q_heads % (num_comb // 2):
        return None
    num_kv_heads = num_comb // 2
    group = num_q_heads // num_kv_heads
    pages_per_chunk = min(pages_per_seq, max(1, KV_CHUNK // page_size))
    # A 2-token step keeps every matmul operand a whole number of (16, 128) bf16 / (8, 128) f32
    # tiles (16 query rows); the second token's rows are masked out of the store when not needed.
    small = min(SMALL_Q_BLOCK, num_tokens)
    big = min(BIG_Q_BLOCK, num_tokens)
    q_blocks = (small,) if num_tokens <= num_seqs or big <= small else (small, big)
    return dict(
        pages_per_chunk=pages_per_chunk,
        num_chunks=pl.cdiv(pages_per_seq, pages_per_chunk),
        q_blocks=q_blocks,
        aligned=(
            head_dim == 128
            and q.dtype == jnp.bfloat16
            and kv_pages.dtype == jnp.bfloat16
            and num_q_heads % 8 == 0
            and _is_pow2(num_q_heads)
            and _is_pow2(group)
            and (pages_per_chunk * page_size) % 128 == 0
        ),
    )


def _run_pallas(q, kv_pages, kv_lens, page_indices, cu_q_lens, plan):
    num_tokens, num_q_heads, head_dim = q.shape
    _, page_size, num_comb, _ = kv_pages.shape
    q_blocks = plan["q_blocks"]
    q_spec = pl.BlockSpec((num_tokens, num_q_heads, head_dim), lambda i, *_: (0, 0, 0))
    scratch = [
        pltpu.VMEM(
            (2, plan["num_chunks"], plan["pages_per_chunk"], page_size, num_comb, head_dim),
            kv_pages.dtype,
        ),
        pltpu.SemaphoreType.DMA((2,)),
        pltpu.VMEM(q.shape, jnp.float32),
    ]
    for qb in q_blocks:
        rows = qb * num_q_heads
        scratch += [
            pltpu.VMEM((rows, 128), jnp.float32),  # running max
            pltpu.VMEM((rows, 128), jnp.float32),  # running denominator
            pltpu.VMEM((rows, head_dim), jnp.float32),  # running numerator
        ]
    on_tpu = jax.default_backend() == "tpu"
    interpret = {} if on_tpu else {"interpret": pltpu.InterpretParams()}
    call = pl.pallas_call(
        functools.partial(
            _kernel, q_blocks=q_blocks, sm_scale=head_dim**-0.5, emulate_views=not on_tpu
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3,
            grid=(1,),
            in_specs=[q_spec, pl.BlockSpec(memory_space=pl.ANY)],
            out_specs=q_spec,
            scratch_shapes=scratch,
        ),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",)),
        out_shape=jax.ShapeDtypeStruct(q.shape, q.dtype),
        name="ragged_paged_attention_seq_loop",
        **interpret,
    )
    return call(kv_lens, page_indices, cu_q_lens, q, kv_pages)


def _run_dense(q, kv_pages, kv_lens, page_indices, cu_q_lens):
    """Plain XLA path in float32, for shapes the kernel's layouts do not cover (the tiny workloads)."""
    num_tokens, num_q_heads, head_dim = q.shape
    _, page_size, num_comb, _ = kv_pages.shape
    num_kv_heads = num_comb // 2
    group = num_q_heads // num_kv_heads
    num_seqs, pages_per_seq = page_indices.shape
    max_kv_len = pages_per_seq * page_size

    paged = kv_pages[page_indices].astype(jnp.float32)
    k = paged[:, :, :, 0::2, :].reshape(num_seqs, max_kv_len, num_kv_heads, head_dim)
    v = paged[:, :, :, 1::2, :].reshape(num_seqs, max_kv_len, num_kv_heads, head_dim)

    token_ids = jnp.arange(num_tokens, dtype=jnp.int32)
    seq_for_q = jnp.sum(token_ids[:, None] >= cu_q_lens[:-1][None, :], axis=1, dtype=jnp.int32) - 1
    q_start = cu_q_lens[seq_for_q]
    q_len = cu_q_lens[seq_for_q + 1] - q_start
    q_pos = kv_lens[seq_for_q] - q_len + token_ids - q_start

    qg = q.astype(jnp.float32).reshape(num_tokens, num_kv_heads, group, head_dim)
    k_for_q = k[seq_for_q].transpose(0, 2, 1, 3)
    v_for_q = v[seq_for_q].transpose(0, 2, 1, 3)
    logits = jnp.einsum("tkgd,tkld->tkgl", qg, k_for_q) * (head_dim**-0.5)
    kv_pos = jnp.arange(max_kv_len, dtype=jnp.int32)
    masked = kv_pos[None, None, None, :] > q_pos[:, None, None, None]
    logits = jnp.where(masked, jnp.asarray(MASK_VALUE, logits.dtype), logits)
    weights = jax.nn.softmax(logits, axis=-1)
    weights = jnp.where(masked, 0.0, weights)
    v_for_q = jnp.where(
        (kv_pos[None, :] < kv_lens[seq_for_q][:, None])[:, None, :, None], v_for_q, 0.0
    )
    out = jnp.einsum("tkgl,tkld->tkgd", weights, v_for_q)
    return out.reshape(num_tokens, num_q_heads, head_dim).astype(q.dtype)


def run(q, kv_pages, kv_lens, page_indices, cu_q_lens, num_seqs):
    del num_seqs  # The contract fixes every sequence active.
    plan = _pallas_plan(q, kv_pages, page_indices)
    if plan is None or not plan["aligned"]:
        return _run_dense(q, kv_pages, kv_lens, page_indices, cu_q_lens)
    return _run_pallas(q, kv_pages, kv_lens, page_indices, cu_q_lens, plan)

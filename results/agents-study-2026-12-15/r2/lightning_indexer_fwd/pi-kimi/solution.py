import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp


def _score_kernel(seq_lens, page_indices, cu_q_lens, q_ref, w_ref, cache_ref,
                  out_ref, *, query_block):
    seq = pl.program_id(0)
    num_seqs = seq_lens.shape[0]
    pages_per_seq = page_indices.shape[0] // num_seqs
    page_size = cache_ref.shape[1] * cache_ref.shape[2]
    head_dim = q_ref.shape[-1]
    num_heads = q_ref.shape[1]
    block_pages = 1
    for candidate in (2, 3, 4):
        if pages_per_seq % candidate == 0:
            block_pages = candidate
    block_size = block_pages * page_size
    num_kv_blocks = (pages_per_seq + block_pages - 1) // block_pages
    q_start = cu_q_lens[seq]
    q_len = cu_q_lens[seq + 1] - q_start
    seq_len = seq_lens[seq]

    def body(q_vmem, w_vmem, kv_ref, scores_ref, q_sem, kv_sem, out_sem):
        def query_body(qb, _):
            token_start = q_start + qb * query_block
            total = jnp.minimum(query_block, q_start + q_len - token_start)
            pltpu.make_async_copy(
                q_ref.at[pl.ds(token_start, total)],
                q_vmem.at[pl.ds(0, total)], q_sem.at[0]
            ).start()
            pltpu.make_async_copy(
                w_ref.at[pl.ds(token_start, total)],
                w_vmem.at[pl.ds(0, total)], out_sem.at[0]
            ).start()
            pltpu.make_async_copy(
                q_vmem.at[pl.ds(0, total)], q_vmem.at[pl.ds(0, total)],
                q_sem.at[0]
            ).wait()
            pltpu.make_async_copy(
                w_vmem.at[pl.ds(0, total)], w_vmem.at[pl.ds(0, total)],
                out_sem.at[0]
            ).wait()
            q = q_vmem[...].reshape((query_block * num_heads, head_dim))
            w = w_vmem[...]

            def fetch(block, buf):
                for j in range(block_pages):
                    page_slot = jnp.minimum(
                        seq * pages_per_seq + block * block_pages + j,
                        page_indices.shape[0] - 1)
                    page = page_indices[page_slot]
                    pltpu.make_async_copy(
                        cache_ref.at[page], kv_ref.at[buf, j], kv_sem.at[buf]
                    ).start()

            fetch(0, 0)

            def kv_body(i, _):
                buf = i & 1
                pltpu.make_async_copy(
                    kv_ref.at[buf], kv_ref.at[buf], kv_sem.at[buf]
                ).wait()

                @pl.when(i + 1 < num_kv_blocks)
                def prefetch():
                    fetch(i + 1, 1 - buf)

                flat = kv_ref[buf].reshape((block_size, cache_ref.shape[-1]))
                keys = pltpu.bitcast(flat[:, :head_dim], jnp.float8_e4m3fn)
                scales = pltpu.bitcast(
                    flat[:, head_dim:head_dim + 1].T, jnp.float8_e8m0fnu
                ).astype(jnp.float32)
                dots = jnp.einsum(
                    "nd,kd->nk", q, keys, preferred_element_type=jnp.float32
                ).reshape((query_block, num_heads, block_size))
                scores = (jnp.maximum(dots, 0.0) * w[:, :, None]).sum(axis=1)
                scores = scores * scales
                rows = qb * query_block + jnp.arange(
                    query_block, dtype=jnp.int32)
                query_position = seq_len - q_len + rows
                positions = (i * block_size + jnp.arange(
                    block_size, dtype=jnp.int32))
                visible = ((positions[None, :] < seq_len)
                           & (positions[None, :] <= query_position[:, None]))
                scores = jnp.where(visible, scores, -jnp.inf)
                scores_ref[:, pl.ds(i * block_size, block_size)] = scores
                return None

            lax.fori_loop(0, num_kv_blocks, kv_body, None)
            pltpu.make_async_copy(
                scores_ref.at[pl.ds(0, total)],
                out_ref.at[pl.ds(token_start, total)], out_sem.at[0]
            ).start()
            pltpu.make_async_copy(
                scores_ref.at[pl.ds(0, total)],
                scores_ref.at[pl.ds(0, total)], out_sem.at[0]
            ).wait()
            return None

        lax.fori_loop(0, (q_len + query_block - 1) // query_block,
                      query_body, None)

    pl.run_scoped(
        body,
        pltpu.VMEM((query_block, num_heads, head_dim), q_ref.dtype),
        pltpu.VMEM((query_block, num_heads), w_ref.dtype),
        pltpu.VMEM((2, block_pages) + cache_ref.shape[1:], cache_ref.dtype),
        pltpu.VMEM((query_block, pages_per_seq * page_size), jnp.float32),
        pltpu.SemaphoreType.DMA((1,)),
        pltpu.SemaphoreType.DMA((2,)),
        pltpu.SemaphoreType.DMA((1,)),
    )


def _scores(q, indexer_weights, cache_kv, seq_lens, page_indices, cu_q_lens):
    num_tokens = q.shape[0]
    num_seqs = seq_lens.shape[0]
    max_kv_len = (page_indices.shape[0] // num_seqs) * (
        cache_kv.shape[1] * cache_kv.shape[2])
    query_block = 1 if num_tokens == num_seqs else 4
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    interpret = (pltpu.InterpretParams()
                 if jax.default_backend() != "tpu" else None)
    out = pl.pallas_call(
        lambda *args: _score_kernel(*args, query_block=query_block),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3,
            in_specs=(hbm, hbm, hbm),
            out_specs=hbm,
            grid=(num_seqs,),
        ),
        out_shape=jax.ShapeDtypeStruct((num_tokens, max_kv_len), jnp.float32),
        compiler_params=pltpu.CompilerParams(disable_bounds_checks=True),
        interpret=interpret,
    )(seq_lens, page_indices, cu_q_lens, q, indexer_weights, cache_kv)
    return out


def run(q, indexer_weights, cache_kv, seq_lens, page_indices, cu_q_lens,
        distribution):
    del distribution
    scores = _scores(q, indexer_weights, cache_kv, seq_lens, page_indices,
                     cu_q_lens)
    top_scores, top_indices = lax.top_k(scores, 16)
    top_indices = jnp.where(jnp.isfinite(top_scores), top_indices, -1)
    return jnp.sort(top_indices.astype(jnp.int32), axis=-1)

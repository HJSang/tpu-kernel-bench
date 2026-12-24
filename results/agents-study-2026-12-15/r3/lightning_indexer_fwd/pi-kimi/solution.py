import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _kernel(q_ref, w_ref, cache_ref, seq_lens_ref, pages_ref,
            cu_ref, dist_ref, out_ref, scores_ref, cache_buf, sems):
    del dist_ref
    seq = pl.program_id(0)
    num_pages, page_size, width = cache_ref.shape
    num_seqs = seq_lens_ref.shape[0]
    pages_per_seq = pages_ref.shape[0] // num_seqs
    pages_per_block = 4 if pages_per_seq % 4 == 0 else 1
    block_size = pages_per_block * page_size
    num_tokens = q_ref.shape[0]
    bq = 1 if num_tokens == num_seqs else 4
    num_heads = q_ref.shape[1]
    head_dim = q_ref.shape[2]
    q_start = cu_ref[seq]
    q_len = cu_ref[seq + 1] - q_start
    seq_len = seq_lens_ref[seq]

    def compute_chunk(chunk, active_bq):
        token = q_start + chunk * bq
        q = q_ref[pl.dslice(token, active_bq)].reshape(
            active_bq * num_heads, head_dim
        )
        weights = w_ref[pl.dslice(token, active_bq)].reshape(
            active_bq * num_heads
        )
        def start_copy(block, slot):
            for j in range(pages_per_block):
                table_page = jnp.minimum(
                    block * pages_per_block + j, pages_per_seq - 1
                )
                page_id = pages_ref[seq * pages_per_seq + table_page]
                pltpu.make_async_copy(
                    cache_ref.at[page_id], cache_buf.at[slot, j],
                    sems.at[slot, j]
                ).start()

        start_copy(0, 0)
        query_pos = (seq_len - q_len + chunk * bq
                     + jnp.arange(active_bq, dtype=jnp.int32))

        def page_loop(block, _):
            slot = block % 2

            def prefetch(_):
                start_copy(block + 1, 1 - slot)
                return None

            lax.cond(block + 1 < used_blocks, prefetch, lambda _: None, None)
            for j in range(pages_per_block):
                page_id = pages_ref[seq * pages_per_seq + jnp.minimum(
                    block * pages_per_block + j, pages_per_seq - 1
                )]
                pltpu.make_async_copy(
                    cache_ref.at[page_id], cache_buf.at[slot, j],
                    sems.at[slot, j]
                ).wait()
            record = cache_buf[slot].reshape(block_size, width)
            keys = lax.bitcast_convert_type(
                record[:, :head_dim], jnp.float8_e4m3fn
            ).astype(jnp.bfloat16)
            scales = lax.bitcast_convert_type(
                record[:, head_dim], jnp.float8_e8m0fnu
            ).astype(jnp.float32)
            dots = jnp.dot(q, keys.T, preferred_element_type=jnp.float32)
            scores = (jnp.maximum(dots, 0.0) * weights[:, None]).reshape(
                active_bq, num_heads, block_size
            ).sum(axis=1) * scales
            positions = (block * block_size
                         + jnp.arange(block_size, dtype=jnp.int32))
            visible = ((positions[None, :] < seq_len)
                       & (positions[None, :] <= query_pos[:, None])
                       & ((chunk * bq + jnp.arange(active_bq) < q_len)[:, None]))
            scores = jnp.where(visible, scores, -jnp.inf)
            scores_ref[pl.dslice(0, active_bq),
                       pl.dslice(block * block_size, block_size)] = scores
            return None

        used_blocks = pl.cdiv(seq_len, block_size)
        lax.fori_loop(0, used_blocks, page_loop, None)

        def clear_page(block, _):
            scores_ref[pl.dslice(0, active_bq),
                       pl.dslice(block * block_size, block_size)] = jnp.full(
                (active_bq, block_size), -jnp.inf, jnp.float32
            )
            return None

        lax.fori_loop(used_blocks, pl.cdiv(pages_per_seq, pages_per_block),
                      clear_page, None)

        def select_query(i, _):
            token_i = token + i

            def select(_):
                num_rows = scores_ref.shape[-1] // 128
                matrix = scores_ref[i].reshape(num_rows, 128)
                row_scores = jnp.max(matrix, axis=1)
                row_cols = lax.argmax(
                    matrix, axis=1, index_dtype=jnp.int32
                )
                rows = jnp.arange(num_rows, dtype=jnp.int32)
                cols = jnp.arange(128, dtype=jnp.int32)
                top_scores = []
                top_indices = []
                for _ in range(16):
                    best_row = lax.argmax(
                        row_scores, axis=0, index_dtype=jnp.int32
                    )
                    best_score = jnp.max(row_scores)
                    best_col = jnp.sum(
                        jnp.where(rows == best_row, row_cols, 0)
                    )
                    top_scores.append(best_score)
                    top_indices.append(best_row * 128 + best_col)
                    row_ref = scores_ref[
                        i, pl.dslice(best_row * 128, 128)
                    ]
                    row_ref = jnp.where(cols == best_col, -jnp.inf, row_ref)
                    scores_ref[
                        i, pl.dslice(best_row * 128, 128)
                    ] = row_ref
                    row_scores = jnp.where(
                        rows == best_row, jnp.max(row_ref), row_scores
                    )
                    row_cols = jnp.where(
                        rows == best_row,
                        lax.argmax(row_ref, axis=0, index_dtype=jnp.int32),
                        row_cols,
                    )
                scores = jnp.stack(top_scores)
                indices = jnp.stack(top_indices)
                out_ref[token_i] = jnp.where(
                    jnp.isfinite(scores), indices, -1
                )
                return None

            lax.cond(chunk * bq + i < q_len, select, lambda _: None, None)
            return None

        lax.fori_loop(0, active_bq, select_query, None)
        return None

    def query_chunk(chunk, _):
        if bq == 1:
            return compute_chunk(chunk, 1)
        return lax.cond(
            q_len == 1,
            lambda _: compute_chunk(chunk, 1),
            lambda _: compute_chunk(chunk, bq),
            None,
        )

    lax.fori_loop(0, pl.cdiv(q_len, bq), query_chunk, None)


def _select(q, indexer_weights, cache_kv, seq_lens, page_indices, cu_q_lens,
            distribution):
    num_pages, page_groups, packing, width = cache_kv.shape
    page_size = page_groups * packing
    cache = cache_kv.reshape(num_pages, page_size, width)
    max_kv_len = (page_indices.shape[0] // seq_lens.shape[0]) * page_size
    bq = 1 if q.shape[0] == seq_lens.shape[0] else 4
    pages_per_seq = page_indices.shape[0] // seq_lens.shape[0]
    pages_per_block = 4 if pages_per_seq % 4 == 0 else 1
    num_tokens = q.shape[0]
    q = jnp.pad(q, ((0, bq - 1), (0, 0), (0, 0)))
    indexer_weights = jnp.pad(indexer_weights, ((0, bq - 1), (0, 0)))
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        _kernel,
        out_shape=jax.ShapeDtypeStruct((num_tokens, 16), jnp.int32),
        grid=(seq_lens.shape[0],),
        scratch_shapes=[
            pltpu.VMEM((bq, max_kv_len), jnp.float32),
            pltpu.VMEM(
                (2, pages_per_block, page_size, width), jnp.uint8
            ),
            pltpu.SemaphoreType.DMA((2, pages_per_block)),
        ],
        **kwargs,
    )(q, indexer_weights, cache, seq_lens, page_indices, cu_q_lens,
      distribution)


@jax.jit
def run(q, indexer_weights, cache_kv, seq_lens, page_indices, cu_q_lens,
        distribution):
    indices = _select(q, indexer_weights, cache_kv, seq_lens, page_indices,
                      cu_q_lens, distribution)
    return jnp.sort(indices, axis=-1)

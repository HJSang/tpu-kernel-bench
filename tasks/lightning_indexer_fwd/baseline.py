"""Plain-XLA implementation; output order is normalized by sorting indices."""

import functools

import jax
from jax import lax
import jax.numpy as jnp

TOP_K = 16


@functools.partial(jax.jit, static_argnames=("head_dim",))
def _run(q, indexer_weights, cache_kv, seq_lens, page_indices, cu_q_lens,
         distribution, head_dim):
    num_pages, page_groups, packing, width = cache_kv.shape
    page_size = page_groups * packing
    flat = cache_kv.reshape(num_pages, page_size, width)
    aligned_dim = ((head_dim + 127) // 128) * 128
    keys = lax.bitcast_convert_type(
        flat[:, :, :head_dim], jnp.float8_e4m3fn
    )
    scales = lax.bitcast_convert_type(
        flat[:, :, aligned_dim], jnp.float8_e8m0fnu
    ).astype(jnp.float32)
    num_seqs = seq_lens.shape[0]
    pages_per_seq = page_indices.shape[0] // num_seqs
    page_table = page_indices.reshape(num_seqs, pages_per_seq)
    max_kv_len = pages_per_seq * page_size
    token_ids = jnp.arange(q.shape[0], dtype=jnp.int32)
    seq_mask = token_ids[:, None] >= cu_q_lens[None, 1:]
    seq_mask = jnp.where(
        jnp.arange(num_seqs)[None, :] < distribution[2], seq_mask, False
    )
    seq_ids = jnp.sum(seq_mask, axis=1)

    def score_token(token):
        seq = seq_ids[token]
        seq_keys = keys[page_table[seq]].reshape(max_kv_len, head_dim)
        seq_scales = scales[page_table[seq]].reshape(max_kv_len)
        dots = jnp.einsum(
            "hd,kd->hk", q[token], seq_keys.astype(jnp.float32),
            preferred_element_type=jnp.float32,
        )
        scores = (
            jnp.maximum(dots, 0.0) * indexer_weights[token, :, None]
        ).sum(axis=0) * seq_scales
        q_len = cu_q_lens[seq + 1] - cu_q_lens[seq]
        query_position = seq_lens[seq] - q_len + token - cu_q_lens[seq]
        positions = jnp.arange(max_kv_len, dtype=jnp.int32)
        visible = (positions < seq_lens[seq]) & (positions <= query_position)
        return jnp.where(visible, scores, -jnp.inf)

    scores = jax.vmap(score_token)(token_ids)
    top_scores, top_indices = lax.top_k(scores, TOP_K)
    top_indices = jnp.where(jnp.isfinite(top_scores), top_indices, -1)
    return jnp.sort(top_indices.astype(jnp.int32), axis=-1)


def run(q, indexer_weights, cache_kv, seq_lens, page_indices, cu_q_lens,
        distribution):
    return _run(
        q, indexer_weights, cache_kv, seq_lens, page_indices, cu_q_lens,
        distribution, q.shape[-1],
    )

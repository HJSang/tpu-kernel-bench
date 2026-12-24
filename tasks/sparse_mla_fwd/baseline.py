"""Materialized plain-XLA SparseMLA over the packed paged cache."""

import jax
from jax import lax
import jax.numpy as jnp

NOPE_DIM = 448
NOPE_SCALE_PERIOD = 64


def _dequantize_cache(cache_kv_nope, cache_kv_rope):
    num_pages, page_size, _ = cache_kv_nope.shape
    words = lax.bitcast_convert_type(cache_kv_nope, jnp.uint32)
    slabs = jnp.stack(
        [((words >> (8 * b)) & 0xFF).astype(jnp.uint8) for b in range(4)],
        axis=-2,
    ).reshape(num_pages, page_size, 512)
    quant = lax.bitcast_convert_type(
        slabs[..., :NOPE_DIM], jnp.float8_e4m3fn
    ).reshape(
        num_pages, page_size, NOPE_DIM // NOPE_SCALE_PERIOD, NOPE_SCALE_PERIOD
    )
    scales = lax.bitcast_convert_type(
        slabs[..., NOPE_DIM:], jnp.float8_e8m0fnu
    )
    nope = (
        quant.astype(jnp.bfloat16) * scales[..., None, :].astype(jnp.bfloat16)
    ).reshape(num_pages, page_size, NOPE_DIM)

    rope_words = lax.bitcast_convert_type(
        cache_kv_rope.reshape(num_pages, page_size, 32), jnp.uint32
    )
    rope_bits = jnp.concatenate(
        [rope_words & 0xFFFF, rope_words >> 16], axis=-1
    ).astype(jnp.uint16)
    rope = lax.bitcast_convert_type(rope_bits, jnp.bfloat16)
    return jnp.concatenate([nope, rope], axis=-1)


def run(q, cache_kv_nope, cache_kv_rope, topk_indices, page_indices,
        cu_q_lens, distribution, attention_sinks, swa_accumulation, swa_l,
        swa_m):
    kv = _dequantize_cache(cache_kv_nope, cache_kv_rope)
    max_num_tokens = q.shape[0]
    _, page_size, _ = cache_kv_nope.shape
    max_num_seqs = cu_q_lens.shape[0] - 1
    pages_per_seq = page_indices.shape[0] // max_num_seqs
    page_table = page_indices.reshape(max_num_seqs, pages_per_seq)

    valid_seq = jnp.arange(max_num_seqs, dtype=jnp.int32) < distribution[2]
    tokens_per_seq = jnp.where(valid_seq, cu_q_lens[1:] - cu_q_lens[:-1], 0)
    seq_ids = jnp.repeat(
        jnp.arange(max_num_seqs, dtype=jnp.int32), tokens_per_seq,
        total_repeat_length=max_num_tokens,
    )
    valid = topk_indices != -1
    safe = jnp.where(valid, topk_indices, 0)
    physical_pages = jnp.take_along_axis(
        page_table[seq_ids], jnp.clip(safe // page_size, 0, pages_per_seq - 1),
        axis=-1,
    )
    gathered = kv[physical_pages, safe % page_size]
    gathered = jnp.where(valid[..., None], gathered, 0)

    logits = jnp.einsum(
        "lhd,lkd->lhk", q, gathered, preferred_element_type=jnp.float32
    )
    logits = jnp.where(
        valid[:, None, :], logits, jnp.finfo(jnp.float32).min
    )
    m = jnp.maximum(swa_m, logits.max(axis=-1))
    previous_scale = jnp.exp(swa_m - m)
    probabilities = jnp.exp(logits - m[..., None])
    denominator = (
        swa_l * previous_scale + probabilities.sum(axis=-1)
        + jnp.exp(attention_sinks[None, :] - m)
    )
    numerator = (
        swa_accumulation.astype(jnp.float32) * previous_scale[..., None]
        + jnp.einsum(
            "lhk,lkd->lhd", probabilities, gathered,
            preferred_element_type=jnp.float32,
        )
    )
    return (numerator / denominator[..., None]).astype(q.dtype)

"""Independent float64 SparseMLA oracle over the packed paged KV cache."""

import ml_dtypes
import numpy as np

NOPE_DIM = 448
NOPE_SCALE_PERIOD = 64


def _dequantize_cache(cache_kv_nope, cache_kv_rope):
    num_pages, page_size, _ = cache_kv_nope.shape
    words = cache_kv_nope.view(np.uint32)
    slabs = np.stack(
        [((words >> (8 * b)) & 0xFF).astype(np.uint8) for b in range(4)],
        axis=-2,
    )
    packed = slabs.reshape(num_pages, page_size, 512)
    quant = packed[..., :NOPE_DIM].view(ml_dtypes.float8_e4m3fn).reshape(
        num_pages, page_size, NOPE_DIM // NOPE_SCALE_PERIOD, NOPE_SCALE_PERIOD
    )
    scales = packed[..., NOPE_DIM:].view(ml_dtypes.float8_e8m0fnu)
    # Match the cache's specified BF16 dequantization before promoting to float64.
    nope = (
        quant.astype(ml_dtypes.bfloat16)
        * scales[..., None, :].astype(ml_dtypes.bfloat16)
    ).reshape(num_pages, page_size, NOPE_DIM)

    rope_words = cache_kv_rope.reshape(num_pages, page_size, 32).view(np.uint32)
    rope_bits = np.concatenate(
        [rope_words & 0xFFFF, rope_words >> 16], axis=-1
    ).astype(np.uint16)
    rope = rope_bits.view(ml_dtypes.bfloat16)
    return np.concatenate([nope, rope], axis=-1).astype(np.float64)


def run(q, cache_kv_nope, cache_kv_rope, topk_indices, page_indices,
        cu_q_lens, distribution, attention_sinks, swa_accumulation, swa_l,
        swa_m):
    kv = _dequantize_cache(cache_kv_nope, cache_kv_rope)
    _, page_size, _ = cache_kv_nope.shape
    num_seqs = int(distribution[2])
    page_table = page_indices.reshape(num_seqs, -1)
    q = q.astype(np.float64)
    attention_sinks = attention_sinks.astype(np.float64)
    swa_accumulation = swa_accumulation.astype(np.float64)
    swa_l = swa_l.astype(np.float64)
    swa_m = swa_m.astype(np.float64)
    outputs = []

    for seq in range(num_seqs):
        start, end = int(cu_q_lens[seq]), int(cu_q_lens[seq + 1])
        indices = topk_indices[start:end]
        valid = indices != -1
        safe = np.where(valid, indices, 0)
        physical_pages = page_table[seq][safe // page_size]
        gathered = kv[physical_pages, safe % page_size]

        logits = np.einsum(
            "lhd,lkd->lhk", q[start:end], gathered, optimize=True
        )
        logits = np.where(valid[:, None, :], logits, -np.inf)
        m = np.maximum(swa_m[start:end], logits.max(axis=-1))
        previous_scale = np.exp(swa_m[start:end] - m)
        probabilities = np.where(
            valid[:, None, :], np.exp(logits - m[..., None]), 0.0
        )
        denominator = (
            swa_l[start:end] * previous_scale
            + probabilities.sum(axis=-1)
            + np.exp(attention_sinks[None, :] - m)
        )
        numerator = (
            swa_accumulation[start:end] * previous_scale[..., None]
            + np.einsum("lhk,lkd->lhd", probabilities, gathered, optimize=True)
        )
        outputs.append(numerator / denominator[..., None])

    return np.concatenate(outputs, axis=0)

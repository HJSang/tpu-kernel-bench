"""Independent NumPy oracle for sorted Lightning Indexer top-k sets."""

import ml_dtypes
import numpy as np

TOP_K = 16


def _dequantize(cache_kv, head_dim):
    num_pages, page_groups, packing, width = cache_kv.shape
    assert packing == 4
    page_size = page_groups * packing
    flat = cache_kv.reshape(num_pages, page_size, width)
    aligned_dim = ((head_dim + 127) // 128) * 128
    keys = flat[:, :, :head_dim].view(ml_dtypes.float8_e4m3fn).astype(np.float64)
    scales = (
        flat[:, :, aligned_dim]
        .view(ml_dtypes.float8_e8m0fnu)
        .astype(np.float64)
    )
    return keys, scales


def run(q, indexer_weights, cache_kv, seq_lens, page_indices, cu_q_lens,
        distribution):
    del distribution
    q = np.asarray(q, dtype=np.float64)
    weights = np.asarray(indexer_weights, dtype=np.float64)
    seq_lens = np.asarray(seq_lens, dtype=np.int64)
    cu_q_lens = np.asarray(cu_q_lens, dtype=np.int64)
    head_dim = q.shape[-1]
    keys, scales = _dequantize(np.asarray(cache_kv, dtype=np.uint8), head_dim)
    page_size = keys.shape[1]
    num_seqs = len(seq_lens)
    pages_per_seq = len(page_indices) // num_seqs
    page_table = np.asarray(page_indices, dtype=np.int64).reshape(
        num_seqs, pages_per_seq
    )
    max_kv_len = pages_per_seq * page_size
    output = np.full((len(q), TOP_K), -1, dtype=np.int32)

    for token in range(len(q)):
        seq = int(np.searchsorted(cu_q_lens, token, side="right") - 1)
        if seq < 0 or seq >= num_seqs:
            continue
        seq_keys = keys[page_table[seq]].reshape(max_kv_len, head_dim)
        seq_scales = scales[page_table[seq]].reshape(max_kv_len)
        dots = np.einsum("hd,kd->hk", q[token], seq_keys, optimize=True)
        scores = (np.maximum(dots, 0.0) * weights[token, :, None]).sum(axis=0)
        scores *= seq_scales
        q_len = cu_q_lens[seq + 1] - cu_q_lens[seq]
        query_position = seq_lens[seq] - q_len + token - cu_q_lens[seq]
        positions = np.arange(max_kv_len)
        visible = (positions < seq_lens[seq]) & (positions <= query_position)
        scores = np.where(visible, scores, -np.inf)
        winners = np.argsort(-scores, kind="stable")[:TOP_K]
        winners = np.where(np.isfinite(scores[winners]), winners, -1)
        output[token] = np.sort(winners.astype(np.int32))

    return output

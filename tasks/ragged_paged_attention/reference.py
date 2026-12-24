"""Ragged paged attention in float64 numpy, following the upstream reference."""
import numpy as np


MASK_VALUE = -0.7 * float(np.finfo(np.float32).max)


def run(q, kv_pages, kv_lens, page_indices, cu_q_lens, num_seqs):
    q = q.astype(np.float64)
    _, _, num_combined_kv_heads, head_dim = kv_pages.shape
    num_kv_heads = num_combined_kv_heads // 2
    num_q_heads = q.shape[1]
    num_query_per_kv = num_q_heads // num_kv_heads
    sm_scale = head_dim ** -0.5
    outputs = []

    for i in range(int(num_seqs[0])):
        q_start = int(cu_q_lens[i])
        q_end = int(cu_q_lens[i + 1])
        q_len = q_end - q_start
        kv_len = int(kv_lens[i])
        indices = page_indices[i]

        k = kv_pages[indices, :, 0::2, :].reshape(-1, num_kv_heads, head_dim)[:kv_len]
        v = kv_pages[indices, :, 1::2, :].reshape(-1, num_kv_heads, head_dim)[:kv_len]
        k = k.astype(np.float64)
        v = v.astype(np.float64)
        k = np.repeat(k, num_query_per_kv, axis=1)
        v = np.repeat(v, num_query_per_kv, axis=1)

        logits = np.einsum("qhd,khd->hqk", q[q_start:q_end], k) * sm_scale
        q_span = (kv_len - q_len) + np.arange(q_len)[None, :, None]
        kv_span = np.arange(kv_len)[None, None, :]
        logits += np.where(q_span < kv_span, MASK_VALUE, 0.0)
        weights = np.exp(logits - logits.max(axis=-1, keepdims=True))
        weights /= weights.sum(axis=-1, keepdims=True)
        outputs.append(np.einsum("hqk,khd->qhd", weights, v))

    return np.concatenate(outputs, axis=0)

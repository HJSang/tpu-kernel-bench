"""Valid, non-degenerate paged caches and ragged serving metadata."""
import ml_dtypes
import numpy as np


def make_inputs(axes, rng):
    num_tokens = axes["max_num_batched_tokens"]
    num_seqs = axes["max_num_seqs"]
    num_q_heads = axes["num_q_heads"]
    num_combined_kv_heads = axes["num_combined_kv_heads"]
    head_dim = axes["head_dim"]
    total_num_pages = axes["total_num_pages"]
    page_size = axes["page_size"]
    pages_per_seq = axes["pages_per_seq"]

    if num_tokens == num_seqs:
        q_lens = np.ones(num_seqs, dtype=np.int64)
    else:
        # Every sequence is active. Put all extra queries in sequence 1 so the
        # mixed workloads always exercise a multi-query, right-aligned causal mask.
        q_lens = np.ones(num_seqs, dtype=np.int64)
        q_lens[1 if num_seqs > 1 else 0] += num_tokens - num_seqs
    cu_q_lens = np.concatenate(
        (np.zeros(1, dtype=np.int64), np.cumsum(q_lens, dtype=np.int64))
    ).astype(np.int32)

    kv_capacity = page_size * pages_per_seq
    kv_lens = rng.integers(q_lens, kv_capacity + 1, size=num_seqs)
    # Deterministic boundaries in every random input set: sequence 0 has no
    # history; sequence 1 ends q_lens[1] tokens beyond the first page boundary.
    kv_lens[0] = q_lens[0]
    if num_seqs > 1:
        kv_lens[1] = min(kv_capacity, page_size + q_lens[1])
    kv_lens = kv_lens.astype(np.int32)

    # All entries are valid physical page numbers. Distinct pages within and
    # across sequences make accidental contiguous-cache addressing visible.
    assert total_num_pages >= num_seqs * pages_per_seq
    page_indices = rng.permutation(total_num_pages)[:num_seqs * pages_per_seq]
    page_indices = page_indices.reshape(num_seqs, pages_per_seq).astype(np.int32)

    q = rng.standard_normal(
        (num_tokens, num_q_heads, head_dim), dtype=np.float32
    ).astype(ml_dtypes.bfloat16)
    kv_pages = rng.standard_normal(
        (total_num_pages, page_size, num_combined_kv_heads, head_dim),
        dtype=np.float32,
    ).astype(ml_dtypes.bfloat16)
    return {
        "q": q,
        "kv_pages": kv_pages,
        "kv_lens": kv_lens,
        "page_indices": page_indices,
        "cu_q_lens": cu_q_lens,
        "num_seqs": np.array([num_seqs], dtype=np.int32),
    }

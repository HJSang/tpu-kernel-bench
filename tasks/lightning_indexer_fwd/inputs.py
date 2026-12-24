"""Deterministic paged-cache inputs following Tokamax's public test contract."""

import ml_dtypes
import numpy as np


def make_inputs(axes, rng):
    q_lens = np.asarray(axes["q_lens"], dtype=np.int32)
    seq_lens = np.asarray(axes["seq_lens"], dtype=np.int32)
    num_seqs = len(q_lens)
    num_tokens = int(q_lens.sum())
    pages_per_seq = axes["pages_per_seq"]
    page_size = axes["page_size"]
    head_dim = axes["head_dim"]
    num_pages = num_seqs * pages_per_seq

    keys = rng.standard_normal((num_pages, page_size, head_dim), dtype=np.float32)
    fp8_max = 448.0  # Finite maximum of FP8 E4M3; numpy.finfo lacks ml_dtypes support here.
    amax = np.clip(np.max(np.abs(keys), axis=-1, keepdims=True), 1e-4, None)
    scale = np.exp2(np.ceil(np.log2(amax / fp8_max)))
    q_fp8 = (keys / scale).astype(ml_dtypes.float8_e4m3fn)
    scale_e8m0 = scale.astype(ml_dtypes.float8_e8m0fnu)
    record = np.concatenate(
        [q_fp8.view(np.uint8), scale_e8m0.view(np.uint8)], axis=-1
    )
    width = ((record.shape[-1] + 127) // 128) * 128
    record = np.pad(record, ((0, 0), (0, 0), (0, width - record.shape[-1])))
    cache_kv = record.reshape(num_pages, page_size // 4, 4, width)

    page_indices = rng.permutation(num_pages).astype(np.int32)
    cu_q_lens = np.concatenate([[0], np.cumsum(q_lens)]).astype(np.int32)
    num_decodes = int(np.argmax(q_lens != 1)) if np.any(q_lens != 1) else num_seqs
    distribution = np.asarray([num_decodes, num_decodes, num_seqs], dtype=np.int32)
    q = rng.standard_normal(
        (num_tokens, axes["num_q_heads"], head_dim), dtype=np.float32
    ).astype("bfloat16")
    indexer_weights = rng.uniform(
        0.25, 1.75, size=(num_tokens, axes["num_q_heads"])
    ).astype(np.float32)
    return {
        "q": q,
        "indexer_weights": indexer_weights,
        "cache_kv": cache_kv,
        "seq_lens": seq_lens,
        "page_indices": page_indices,
        "cu_q_lens": cu_q_lens,
        "distribution": distribution,
    }

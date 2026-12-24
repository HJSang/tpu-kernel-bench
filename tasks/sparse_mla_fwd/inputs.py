"""Packed SparseMLA inputs following Tokamax's public test-generation contract."""

import ml_dtypes
import numpy as np

NOPE_DIM = 448
NOPE_SCALE_PERIOD = 64
HEAD_DIM = 512
FP8_MAX = 448.0


def _pack_cache(kv):
    """Packs BF16 [pages,page_size,512] into the two INT32 cache arrays."""
    num_pages, page_size, _ = kv.shape
    nope = kv[..., :NOPE_DIM].reshape(
        num_pages, page_size, NOPE_DIM // NOPE_SCALE_PERIOD, NOPE_SCALE_PERIOD
    )
    amax = np.clip(np.max(np.abs(nope), axis=-2, keepdims=True), 1e-4, None)
    scales = np.exp2(np.ceil(np.log2(amax.astype(np.float32) / FP8_MAX)))
    quant = (nope / scales).astype(ml_dtypes.float8_e4m3fn)
    scales = scales.astype(ml_dtypes.float8_e8m0fnu)
    slabs = np.concatenate(
        [quant.reshape(num_pages, page_size, NOPE_DIM).view(np.uint8),
         np.squeeze(scales, axis=-2).view(np.uint8)],
        axis=-1,
    ).reshape(num_pages, page_size, 4, 128).astype(np.uint32)
    nope_words = (
        slabs[..., 0, :] | (slabs[..., 1, :] << 8)
        | (slabs[..., 2, :] << 16) | (slabs[..., 3, :] << 24)
    )

    rope_bits = kv[..., NOPE_DIM:].view(np.uint16).astype(np.uint32)
    rope_words = rope_bits[..., :32] | (rope_bits[..., 32:] << 16)
    return (
        nope_words.view(np.int32),
        rope_words.reshape(num_pages, page_size // 4, 128).view(np.int32),
    )


def make_inputs(axes, rng):
    q_lens = np.asarray(axes["q_lens"], dtype=np.int32)
    kv_lens = np.asarray(axes["kv_lens"], dtype=np.int32)
    num_seqs = len(q_lens)
    num_tokens = int(q_lens.sum())
    num_heads = axes["num_heads"]
    topk = axes["topk"]
    page_size = axes["page_size"]
    pages_per_seq = axes["pages_per_seq"]
    num_pages = num_seqs * pages_per_seq
    assert num_tokens == axes["num_tokens"]
    assert num_pages == axes["num_pages"]
    assert topk > 0 and topk % 128 == 0
    assert np.all(kv_lens >= q_lens)
    assert np.all(kv_lens <= page_size * pages_per_seq)

    topk_indices = np.full((num_tokens, topk), -1, dtype=np.int32)
    row = 0
    for q_len, kv_len in zip(q_lens, kv_lens):
        for _ in range(int(q_len)):
            selected = rng.permutation(int(kv_len))[:topk]
            topk_indices[row, :len(selected)] = selected
            row += 1
    if axes.get("empty_retrieval", False):
        topk_indices.fill(-1)

    # Distinct random pages make accidental contiguous or logical-page addressing visible.
    page_indices = rng.permutation(num_pages).astype(np.int32)
    cu_q_lens = np.concatenate([[0], np.cumsum(q_lens)]).astype(np.int32)
    num_decodes = int(np.argmax(q_lens != 1)) if np.any(q_lens != 1) else num_seqs
    distribution = np.asarray([num_decodes, num_decodes, num_seqs], dtype=np.int32)

    q = (
        rng.random((num_tokens, num_heads, HEAD_DIM), dtype=np.float32)
        * axes.get("q_scale", 1.0)
    ).astype(ml_dtypes.bfloat16)
    kv = rng.random(
        (num_pages, page_size, HEAD_DIM), dtype=np.float32
    ).astype(ml_dtypes.bfloat16)
    cache_kv_nope, cache_kv_rope = _pack_cache(kv)
    return {
        "q": q,
        "cache_kv_nope": cache_kv_nope,
        "cache_kv_rope": cache_kv_rope,
        "topk_indices": topk_indices,
        "page_indices": page_indices,
        "cu_q_lens": cu_q_lens,
        "distribution": distribution,
        "attention_sinks": rng.random((num_heads,), dtype=np.float32),
        "swa_accumulation": rng.random(
            (num_tokens, num_heads, HEAD_DIM), dtype=np.float32
        ).astype(ml_dtypes.bfloat16),
        "swa_l": rng.random((num_tokens, num_heads), dtype=np.float32),
        "swa_m": rng.random((num_tokens, num_heads), dtype=np.float32),
    }

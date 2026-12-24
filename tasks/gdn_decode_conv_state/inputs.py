"""Deterministic ragged GDN inputs with live, noncontiguous state slots."""

import numpy as np


def make_inputs(axes, rng):
    if "lengths" in axes:
        lengths = np.asarray(axes["lengths"], dtype=np.int32)
    else:
        lengths = np.ones((axes["decode_batch"],), dtype=np.int32)
    num_reqs = len(lengths)
    num_tokens = axes["num_tokens"]
    num_slots = axes["num_slots"]
    n_kq = axes["num_kq_heads"]
    n_v = axes["num_v_heads"]
    d_k = d_v = 128
    qkv_dim = 2 * n_kq * d_k + n_v * d_v
    assert num_reqs == axes["num_reqs"]
    assert num_tokens >= int(lengths.sum())
    assert qkv_dim == axes["qkv_dim"]
    assert n_v * d_v == axes["num_value_dim"]
    assert n_v % n_kq == 0

    if "context_lens" in axes:
        context_lens = np.asarray(axes["context_lens"], dtype=np.int32)
    else:
        context_lens = np.full(
            num_reqs, axes.get("context_len", 0), dtype=np.int32
        )
    assert context_lens.shape == lengths.shape
    assert np.all(context_lens >= 0)
    seq_lens = lengths + context_lens

    if "state_slots" in axes:
        state_slots = np.asarray(axes["state_slots"], dtype=np.int32)
    else:
        state_slots = np.arange(1, num_reqs + 1, dtype=np.int32)
    assert state_slots.shape == (num_reqs,)
    assert len(np.unique(state_slots)) == num_reqs
    assert np.all(state_slots > 0) and np.all(state_slots < num_slots)

    num_decodes = axes["num_decodes"]
    assert np.all(lengths[:num_decodes] == 1)
    assert np.all(lengths[num_decodes:] > 1)
    query_start_loc = np.concatenate(
        [np.zeros(1, dtype=np.int32), np.cumsum(lengths, dtype=np.int32)]
    ).astype(np.int32)
    distribution = np.asarray(
        [num_decodes, num_reqs, num_reqs], dtype=np.int32
    )

    def bf16(shape, scale=1.0):
        return (scale * rng.standard_normal(shape, dtype=np.float32)).astype(
            "bfloat16"
        )

    return {
        "qkv": bf16((num_tokens, qkv_dim), 0.5),
        "b": bf16((num_tokens, n_v), 0.5),
        "a": bf16((num_tokens, n_v), 0.5),
        # Every slot starts nonzero: fresh-slot masking and untouched-slot
        # preservation are therefore both visible to the correctness check.
        "conv_state": (0.25 * rng.standard_normal(
            (num_slots, 3, qkv_dim), dtype=np.float32
        )),
        "recurrent_state": (0.02 * rng.standard_normal(
            (num_slots, n_v, d_k, d_v), dtype=np.float32
        )),
        "conv_weight": bf16((qkv_dim, 1, 4), 0.5),
        "conv_bias": bf16((qkv_dim,), 0.1),
        "a_log": np.log(rng.uniform(0.5, 1.5, size=(n_v,)).astype(np.float32)),
        "dt_bias": bf16((n_v,), 0.25),
        "query_start_loc": query_start_loc,
        "state_indices": state_slots,
        "distribution": distribution,
        "seq_lens": seq_lens.astype(np.int32),
    }

"""Plausible cache-bound and GQA-layout mistakes; `ref` is reference.py."""


def attend_full_capacity(ref, q, k_cache, v_cache, seq_lens):
    return ref.attention(q, k_cache, v_cache, seq_lens, full_capacity=True)


def exclude_current_token(ref, q, k_cache, v_cache, seq_lens):
    return ref.attention(q, k_cache, v_cache, seq_lens, off_by_one=True)


def round_robin_heads(ref, q, k_cache, v_cache, seq_lens):
    return ref.attention(q, k_cache, v_cache, seq_lens, round_robin=True)


MUTANTS = [attend_full_capacity, exclude_current_token, round_robin_heads]

"""Plausible masking, GQA-layout, and scaling mistakes; `ref` is reference.py."""


def no_causal_mask(ref, q, k, v):
    return ref.attention(q, k, v, causal=False)


def round_robin_heads(ref, q, k, v):
    return ref.attention(q, k, v, round_robin=True)


def hidden_per_head_scale(ref, q, k, v):  # Qwen3-30B's 2048/32 = 64, not head_dim 128
    return ref.attention(q, k, v, scale=64.0 ** -0.5)


MUTANTS = [no_causal_mask, round_robin_heads, hidden_per_head_scale]

"""Plausible attention mistakes; the 1100-token correctness input exercises both window boundaries."""


def window_1025(ref, q, k, v):
    return ref.attention(q, k, v, window=ref.WINDOW + 1)


def head_dim_scale(ref, q, k, v):
    return ref.attention(q, k, v, scale=q.shape[-1] ** -0.5)


def no_sliding_window(ref, q, k, v):
    return ref.attention(q, k, v, window=q.shape[1] + 1)


MUTANTS = [window_1025, head_dim_scale, no_sliding_window]

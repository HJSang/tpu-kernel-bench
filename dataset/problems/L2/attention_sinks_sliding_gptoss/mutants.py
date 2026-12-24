"""Plausible sliding-attention mistakes; each must fail every correctness-only workload."""


def no_sinks(ref, q, k, v, sinks):
    return ref.attention(q, k, v, sinks, use_sinks=False).transpose(0, 2, 1, 3)


def window_129(ref, q, k, v, sinks):
    return ref.attention(q, k, v, sinks, window=129).transpose(0, 2, 1, 3)


def sink_in_numerator(ref, q, k, v, sinks):
    return ref.attention(q, k, v, sinks, sink_numerator=True).transpose(0, 2, 1, 3)


MUTANTS = [no_sinks, window_129, sink_in_numerator]

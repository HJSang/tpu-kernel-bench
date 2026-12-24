"""Plausible router mistakes; each fails every correctness-only workload. `ref` is reference.py."""


def no_renormalization(ref, logits):
    return ref.finish(*ref.route(logits, normalize=False))


def ascending_probability_order(ref, logits):
    return ref.finish(*ref.route(logits, descending=False))


MUTANTS = [no_renormalization, ascending_probability_order]

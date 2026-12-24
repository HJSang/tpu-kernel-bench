"""Plausible layer mistakes; each fails the correctness-only workload. `ref` is reference.py."""


def attend_to_poison_slots(ref, **inputs):
    return ref.run(**inputs, _attend_poison=True)


def no_qk_norm(ref, **inputs):
    return ref.run(**inputs, _qk_norm=False)


def unnormalized_topk_weights(ref, **inputs):
    return ref.run(**inputs, _renormalize_router=False)


MUTANTS = [attend_to_poison_slots, no_qk_norm, unnormalized_topk_weights]

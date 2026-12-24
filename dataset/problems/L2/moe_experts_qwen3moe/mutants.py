"""Plausible expert mistakes; each fails every correctness-only workload. `ref` is reference.py."""


def forgetting_weights(ref, **inputs):
    return ref.run(**inputs, _use_weights=False)


def gate_up_swapped(ref, **inputs):
    return ref.run(**inputs, _swap_gate_up=True)


def wrong_expert(ref, **inputs):
    inputs = dict(inputs)
    inputs["topk_ids"] = (inputs["topk_ids"] + 1) % inputs["w_gate_up"].shape[0]
    return ref.run(**inputs)


MUTANTS = [forgetting_weights, gate_up_swapped, wrong_expert]

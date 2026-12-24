"""Plausible full-layer mistakes. `ref` is reference.py."""


def no_state_decay(ref, **inputs):
    return ref.run(**inputs, _use_decay=False)


def swap_q_and_k_blocks(ref, **inputs):
    return ref.run(**inputs, _swap_qk=True)


def mlp_without_up_projection(ref, **inputs):
    return ref.run(**inputs, _use_up=False)


MUTANTS = [no_state_decay, swap_q_and_k_blocks, mlp_without_up_projection]

"""Plausible grouped-head and recurrent-order mistakes. `ref` is reference.py."""


def no_state_decay(ref, q, k, v, beta, g, initial_state):
    return ref._run(q, k, v, beta, g, initial_state, use_decay=False)


def read_output_before_update(ref, q, k, v, beta, g, initial_state):
    return ref._run(q, k, v, beta, g, initial_state, read_after_update=False)


def tile_instead_of_repeat_interleave(ref, q, k, v, beta, g, initial_state):
    return ref._run(q, k, v, beta, g, initial_state, tile_heads=True)


MUTANTS = [no_state_decay, read_output_before_update, tile_instead_of_repeat_interleave]

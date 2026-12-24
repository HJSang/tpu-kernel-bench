"""Plausible RoPE layout, width, and frequency mistakes. `ref` is reference.py."""


def rotate_all_dims(ref, q, k, positions):
    return ref.apply(q, k, positions, rotary_dim=256)


def adjacent_pair_interleaving(ref, q, k, positions):
    return ref.apply(q, k, positions, interleaved=True)


def wrong_theta(ref, q, k, positions):
    return ref.apply(q, k, positions, theta=1000000.0)


MUTANTS = [rotate_all_dims, adjacent_pair_interleaving, wrong_theta]

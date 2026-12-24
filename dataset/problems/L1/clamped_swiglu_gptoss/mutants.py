"""Plausible activation mistakes; each must fail every correctness-only workload."""


def no_clamp(ref, gate_up):
    return ref.activate(gate_up, clamp=False)


def contiguous_halves(ref, gate_up):
    return ref.activate(gate_up, layout="halves")


def missing_plus_one(ref, gate_up):
    return ref.activate(gate_up, plus_one=False)


MUTANTS = [no_clamp, contiguous_halves, missing_plus_one]

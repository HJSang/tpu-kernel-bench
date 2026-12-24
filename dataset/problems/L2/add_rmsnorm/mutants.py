"""Plausible fusion and norm mistakes; `ref` is reference.py."""


def no_residual(ref, residual, x, weight):
    return ref.rms(x, weight), ref.bf16(x)


def one_plus_weight(ref, residual, x, weight):  # the Gemma form
    h = ref.add(residual, x)
    return ref.rms(h, weight, one_plus=True), h


def normalize_before_add(ref, residual, x, weight):
    h = ref.add(residual, x)
    return ref.bf16(ref.rms(x, weight) + ref.f64(residual)), h


MUTANTS = [no_residual, one_plus_weight, normalize_before_add]

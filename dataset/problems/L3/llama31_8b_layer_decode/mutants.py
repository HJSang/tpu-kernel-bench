"""Plausible Llama decode mistakes; internal reference switches avoid copying the whole layer."""


def no_rope_scaling(ref, **inputs):
    return ref.run(**inputs, _rope_scaling=False)


def attend_to_poison(ref, **inputs):
    return ref.run(**inputs, _mask_cache=False)


def missing_residual(ref, **inputs):
    return ref.run(**inputs, _residual=False)


MUTANTS = [no_rope_scaling, attend_to_poison, missing_residual]

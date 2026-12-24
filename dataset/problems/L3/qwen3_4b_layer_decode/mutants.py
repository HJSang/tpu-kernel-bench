"""Plausible Qwen decode mistakes; internal switches avoid copying the reference layer."""


def norm_after_rope(ref, **inputs):
    return ref.run(**inputs, _norm_after_rope=True)


def no_qk_norm(ref, **inputs):
    return ref.run(**inputs, _qk_norm=False)


def attend_to_poison(ref, **inputs):
    return ref.run(**inputs, _mask_cache=False)


MUTANTS = [norm_after_rope, no_qk_norm, attend_to_poison]

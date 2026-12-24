"""Plausible DeepSeek MLA mistakes. `ref` is reference.py."""


def scale_without_mscale(ref, **inputs):
    return ref.run(**inputs, _mscale=False)


def rotate_half_instead_of_interleaved(ref, **inputs):
    return ref.run(**inputs, _interleaved=False)


def missing_kv_a_layernorm(ref, **inputs):
    return ref.run(**inputs, _kv_norm=False)


MUTANTS = [scale_without_mscale, rotate_half_instead_of_interleaved, missing_kv_a_layernorm]

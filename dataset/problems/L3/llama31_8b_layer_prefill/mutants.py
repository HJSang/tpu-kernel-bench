"""Plausible causal-prefill mistakes; internal switches avoid copying the reference layer."""


def no_causal_mask(ref, **inputs):
    return ref.run(**inputs, _causal=False)


def positions_off_by_one(ref, **inputs):
    return ref.run(**inputs, _position_offset=1)


MUTANTS = [no_causal_mask, positions_off_by_one]

"""Drop the causal mask so future keys can influence earlier queries."""


def unmasked(ref, **inputs):
    return ref.run(**inputs, causal=False)


MUTANTS = [unmasked]

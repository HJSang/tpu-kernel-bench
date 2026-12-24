"""Plausible Gemma sliding-layer mistakes. `ref` is reference.py."""


def global_rope(ref, **inputs):
    return ref.run(**inputs, _global_rope=True)


def no_sliding_window(ref, **inputs):
    return ref.run(**inputs, _window=None)


def missing_post_feedforward_norm(ref, **inputs):
    return ref.run(**inputs, _post_ffn=False)


MUTANTS = [global_rope, no_sliding_window, missing_post_feedforward_norm]

"""Plausible gpt-oss layer mistakes. `ref` is reference.py."""


def no_attention_sinks(ref, **inputs):
    return ref.run(**inputs, _use_sinks=False)


def missing_attention_biases(ref, **inputs):
    return ref.run(**inputs, _attention_biases=False)


def softmax_over_all_experts(ref, **inputs):
    return ref.run(**inputs, _router_all=True)


MUTANTS = [no_attention_sinks, missing_attention_biases, softmax_over_all_experts]

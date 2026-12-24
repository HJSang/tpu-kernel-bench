"""Plausible noaux_tc router mistakes."""


def bias_used_in_weights(ref, logits, e_score_correction_bias):
    return ref._route(logits, e_score_correction_bias, bias_in_weights=True)


def no_group_limit(ref, logits, e_score_correction_bias):
    return ref._route(logits, e_score_correction_bias, group_limit=False)


def missing_routed_scaling(ref, logits, e_score_correction_bias):
    return ref._route(logits, e_score_correction_bias, scale=1.0)


MUTANTS = [bias_used_in_weights, no_group_limit, missing_routed_scaling]

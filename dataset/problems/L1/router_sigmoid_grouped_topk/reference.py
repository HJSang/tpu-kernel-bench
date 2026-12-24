"""DeepSeek-V3 noaux_tc router oracle. Router math is float32; returned oracle arrays are float64 for NaN ties."""
import numpy as np

TIE_GAP = 2e-4


def _route(logits, e_score_correction_bias, group_limit=True, bias_in_weights=False, scale=2.5):
    logits = np.asarray(logits, np.float32)
    bias = np.asarray(e_score_correction_bias, np.float32)
    tokens = logits.shape[0]
    scores = (1.0 / (1.0 + np.exp(-logits))).astype(np.float32)
    choice = (scores + bias).astype(np.float32)

    grouped = choice.reshape(tokens, 8, 32)
    top_two = np.partition(grouped, -2, axis=-1)[..., -2:]
    group_scores = top_two.sum(axis=-1, dtype=np.float32)
    group_order = np.argsort(-group_scores, axis=-1, kind="stable")
    rows = np.arange(tokens)
    group_gap = group_scores[rows, group_order[:, 3]] - group_scores[rows, group_order[:, 4]]

    if group_limit:
        eligible = np.zeros((tokens, 8, 32), dtype=bool)
        for slot in range(4):
            group = group_order[:, slot]
            eligible[rows, group] = True
        eligible = eligible.reshape(tokens, 256)
    else:
        eligible = np.ones((tokens, 256), dtype=bool)
        group_gap = np.full(tokens, np.inf)
    masked = np.where(eligible, choice, np.float32(-np.inf))
    order = np.argsort(-masked, axis=-1, kind="stable")
    selected = order[:, :8]
    top9 = np.take_along_axis(masked, order[:, :9], axis=-1)
    expert_gap = np.min(top9[:, :8] - top9[:, 1:], axis=-1)  # ids are ordered: every adjacent pair and the cut

    weight_scores = choice if bias_in_weights else scores
    weights = np.take_along_axis(weight_scores, selected, axis=-1).astype(np.float32)
    weights = (weights / (weights.sum(axis=-1, keepdims=True, dtype=np.float32) + np.float32(1e-20))).astype(np.float32)
    weights = (weights * np.float32(scale)).astype(np.float32)
    ambiguous = (group_gap < TIE_GAP) | (expert_gap < TIE_GAP)
    ids = selected.astype(np.float64)
    weights = weights.astype(np.float64)
    ids[ambiguous] = np.nan
    weights[ambiguous] = np.nan
    return ids, weights


def run(logits, e_score_correction_bias):
    return _route(logits, e_score_correction_bias)

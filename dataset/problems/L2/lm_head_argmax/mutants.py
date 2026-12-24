"""Plausible greedy-selection mistakes; each must fail every correctness workload."""
import numpy as np


def argmax_over_rolled_vocab(ref, hidden, lm_head):
    scores = ref.logits(hidden, lm_head)
    ids = np.argmax(np.roll(scores, 1, axis=1), axis=1).astype(np.float64)
    return ids, np.max(scores, axis=1).astype(np.float64)


def return_second_best(ref, hidden, lm_head):
    scores = ref.logits(hidden, lm_head)
    ids = np.argsort(-scores, axis=1, kind="stable")[:, 1]
    return ids.astype(np.float64), scores[np.arange(scores.shape[0]), ids].astype(np.float64)


MUTANTS = [argmax_over_rolled_vocab, return_second_best]

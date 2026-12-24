"""Float64 LM-head oracle, rounded to float32 logits before exact greedy selection and tie masking."""
import numpy as np

TIE_GAP = 2e-4


def f64(x):
    return np.asarray(x, np.float64)


def logits(hidden, lm_head):
    batch, vocab = hidden.shape[0], lm_head.shape[1]
    out = np.empty((batch, vocab), np.float32)
    hidden64 = f64(hidden)
    for start in range(0, vocab, 4096):
        end = min(start + 4096, vocab)
        out[:, start:end] = (hidden64 @ f64(lm_head[:, start:end])).astype(np.float32)
    return out


def run(hidden, lm_head):
    scores = logits(hidden, lm_head)
    ids = np.argmax(scores, axis=1)
    best = np.max(scores, axis=1).astype(np.float64)
    second = np.partition(scores, scores.shape[1] - 2, axis=1)[:, -2]
    ambiguous = best - second < TIE_GAP
    tokens = ids.astype(np.float64)
    tokens[ambiguous] = np.nan
    best[ambiguous] = np.nan
    return tokens, best

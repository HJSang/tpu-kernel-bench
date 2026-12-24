"""Float64 NumPy oracle; row tiles bound peak logit storage."""

import numpy as np

BLOCK_ROWS = 128


def run(x, labels, w):
    x = np.asarray(x, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    batch = x.shape[0]
    dx = np.empty_like(x)
    dw = np.zeros_like(w)
    loss = 0.0

    for start in range(0, batch, BLOCK_ROWS):
        stop = min(start + BLOCK_ROWS, batch)
        xb = x[start:stop]
        labels_b = labels[start:stop]
        logits = xb @ w
        row_max = np.max(logits, axis=1, keepdims=True)
        exp_logits = np.exp(logits - row_max)
        normalizer = np.sum(exp_logits, axis=1, keepdims=True)
        lse = row_max[:, 0] + np.log(normalizer[:, 0])
        loss += np.sum(lse - logits[np.arange(stop - start), labels_b])
        probs = exp_logits / normalizer
        probs[np.arange(stop - start), labels_b] -= 1.0
        dx[start:stop] = probs @ w.T
        dw += xb.T @ probs

    return np.asarray(loss, dtype=np.float64), dx, dw

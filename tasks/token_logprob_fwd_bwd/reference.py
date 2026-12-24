"""Independent float64 NumPy oracle for token log-probabilities and their VJP."""

import numpy as np

BLOCK_ROWS = 8


def run(logits, token_ids, dlogprob):
    token_ids = np.asarray(token_ids, dtype=np.int64)
    dlogprob = np.asarray(dlogprob, dtype=np.float64)
    m, vocab = logits.shape
    if token_ids.shape != (m,) or dlogprob.shape != (m,):
        raise ValueError("token_ids and dlogprob must both have shape [M]")

    logprob = np.empty(m, dtype=np.float64)
    dlogits = np.empty((m, vocab), dtype=np.float64)
    for start in range(0, m, BLOCK_ROWS):
        stop = min(start + BLOCK_ROWS, m)
        rows = np.arange(stop - start)
        ids = token_ids[start:stop]
        cotangent = dlogprob[start:stop]
        x = np.asarray(logits[start:stop], dtype=np.float64)

        row_max = np.max(x, axis=1, keepdims=True)
        exp_shifted = np.exp(x - row_max)
        normalizer = np.sum(exp_shifted, axis=1, keepdims=True)
        lse = row_max[:, 0] + np.log(normalizer[:, 0])
        logprob[start:stop] = x[rows, ids] - lse

        probabilities = exp_shifted / normalizer
        gradient = -probabilities * cotangent[:, None]
        gradient[rows, ids] += cotangent
        dlogits[start:stop] = gradient

    return logprob, dlogits

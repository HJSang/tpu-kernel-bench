"""Analytic VJP of causal scaled dot-product attention, in float64 NumPy only."""
import numpy as np


def run(q, k, v, do):
    q, k, v, do = (x.astype(np.float64) for x in (q, k, v, do))
    dq = np.empty_like(q)
    dk = np.empty_like(k)
    dv = np.empty_like(v)
    scale = q.shape[-1] ** -0.5
    future = np.triu(np.ones((q.shape[2], k.shape[2]), dtype=bool), 1)

    for b in range(q.shape[0]):
        for h in range(q.shape[1]):
            # S = scale * Q K^T, with S[i, j] = -infinity when j > i.
            # P = softmax(S) and O = P V. For L = <do, O>, define
            # A = dL/dP = do V^T and D[i] = sum_d do[i,d] O[i,d].
            # Softmax differentiation gives
            #   dL/dS[i,j] = P[i,j] * (A[i,j] - D[i]),
            # where D[i] = sum_j P[i,j] A[i,j] = sum_d do[i,d] O[i,d].
            scores = scale * (q[b, h] @ k[b, h].T)
            scores[future] = -np.inf
            exp_scores = np.exp(scores - scores.max(axis=-1, keepdims=True))
            p = exp_scores / exp_scores.sum(axis=-1, keepdims=True)
            out = p @ v[b, h]

            dp = do[b, h] @ v[b, h].T
            delta = np.sum(out * do[b, h], axis=-1, keepdims=True)
            dscores = p * (dp - delta)
            dscores[future] = 0.0

            # Chain rule through S = scale * Q K^T and O = P V.
            dq[b, h] = scale * (dscores @ k[b, h])
            dk[b, h] = scale * (dscores.T @ q[b, h])
            dv[b, h] = p.T @ do[b, h]

    return dq, dk, dv

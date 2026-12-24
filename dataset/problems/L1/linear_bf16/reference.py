"""Float64 oracle for a bias-free HF Linear; output-column blocks bound temporary memory."""
import ml_dtypes
import numpy as np


def bf16(x):
    return np.asarray(x, np.float64).astype(ml_dtypes.bfloat16).astype(np.float64)


def f64(x):
    return np.asarray(x, np.float64)


def linear(x, w):
    x = f64(x)
    out = np.empty((x.shape[0], w.shape[1]), dtype=np.float64)
    for start in range(0, w.shape[1], 512):
        stop = min(start + 512, w.shape[1])
        out[:, start:stop] = bf16(x @ f64(w[:, start:stop]))
    return out


def run(x, w):
    return linear(x, w)

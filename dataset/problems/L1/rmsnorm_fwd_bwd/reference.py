"""Float64 Qwen3RMSNorm forward and VJP; gradients ignore bf16 roundings in the forward."""
import ml_dtypes
import numpy as np

EPS = 1e-6


def bf16(x):
    return np.asarray(x, np.float64).astype(ml_dtypes.bfloat16).astype(np.float64)


def f64(x):
    return np.asarray(x, np.float64)


def run(x, weight, dy):
    rows, hidden = x.shape
    w = f64(weight)
    y = np.empty(x.shape, np.float64)
    dx = np.empty(x.shape, np.float64)
    dweight = np.zeros(hidden, np.float64)
    for start in range(0, rows, 1024):
        end = min(start + 1024, rows)
        xb, dyb = f64(x[start:end]), f64(dy[start:end])
        rstd = 1.0 / np.sqrt(np.mean(xb * xb, axis=-1, keepdims=True) + EPS)
        normed = xb * rstd
        y[start:end] = bf16(w * bf16(normed))
        g = dyb * w
        dxb = rstd * g - xb * (rstd ** 3 / hidden) * np.sum(g * xb, axis=-1, keepdims=True)
        dx[start:end] = bf16(dxb)
        dweight += np.sum(dyb * normed, axis=0)
    return y, dx, dweight

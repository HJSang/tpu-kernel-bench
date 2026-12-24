"""Float64 Qwen3 SwiGLU VJP using HF-rounded saved activations; token chunks bound CPU memory."""
import ml_dtypes
import numpy as np


def bf16(x):
    return np.asarray(x, np.float64).astype(ml_dtypes.bfloat16).astype(np.float64)


def f64(x):
    return np.asarray(x, np.float64)


def silu(x):
    return x / (1.0 + np.exp(-x))


def silu_derivative(x):
    sigmoid = 1.0 / (1.0 + np.exp(-x))
    return sigmoid * (1.0 + x * (1.0 - sigmoid))


def run(x, w_gate, w_up, w_down, dy):
    tokens = x.shape[0]
    wg, wu, wd = f64(w_gate), f64(w_up), f64(w_down)
    dx = np.empty(x.shape, np.float64)
    dw_gate = np.zeros(wg.shape, np.float64)
    dw_up = np.zeros(wu.shape, np.float64)
    dw_down = np.zeros(wd.shape, np.float64)
    for start in range(0, tokens, 128):
        end = min(start + 128, tokens)
        xb, dyb = f64(x[start:end]), f64(dy[start:end])
        g, u = bf16(xb @ wg), bf16(xb @ wu)
        a = bf16(silu(g))
        h = bf16(a * u)
        dh = dyb @ wd.T
        dg = (dh * u) * silu_derivative(g)
        du = dh * a
        dx[start:end] = bf16(dg @ wg.T + du @ wu.T)
        dw_gate += xb.T @ dg
        dw_up += xb.T @ du
        dw_down += h.T @ dyb
    return dx, dw_gate, dw_up, dw_down

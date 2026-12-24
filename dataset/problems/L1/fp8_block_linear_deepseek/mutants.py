"""Plausible mistakes; each must fail on at least one correctness workload. `ref` is reference.py."""
import numpy as np


def _gemm(ref, xq, sx, wq, w_scale):
    n = wq.shape[1]
    out = np.zeros((xq.shape[0], n))
    for b in range(xq.shape[1]):
        col = np.repeat(np.asarray(w_scale[b], np.float64), ref.BLOCK)[:n]
        out += sx[:, b, None] * (xq[:, b] @ wq[b * ref.BLOCK:(b + 1) * ref.BLOCK]) * col[None, :]
    return ref.bf16(out)


def activations_not_quantized(ref, x, w, w_scale):
    g = np.asarray(x, np.float64).reshape(x.shape[0], -1, ref.BLOCK)
    return _gemm(ref, g, np.ones(g.shape[:2]), np.asarray(w, np.float64), w_scale)


def weight_scale_ignored(ref, x, w, w_scale):
    xq, sx = ref.quant_act(x)
    return _gemm(ref, xq, sx, np.asarray(w, np.float64), np.ones_like(w_scale))


def float_activation_scale(ref, x, w, w_scale):  # DeepSeek-V3 float scales instead of the UE8M0 contract
    g = np.asarray(x, np.float32).reshape(x.shape[0], -1, ref.BLOCK)
    s = (np.maximum(np.abs(g).max(axis=-1), np.float32(1e-10)) / ref.FP8_MAX).astype(np.float32)
    xq = (g / s[..., None]).astype(np.float32).astype(ref.ml_dtypes.float8_e4m3fn).astype(np.float64)
    return _gemm(ref, xq, s.astype(np.float64), np.asarray(w, np.float64), w_scale)


def weight_scales_reversed_over_k(ref, x, w, w_scale):
    xq, sx = ref.quant_act(x)
    return _gemm(ref, xq, sx, np.asarray(w, np.float64), np.asarray(w_scale)[::-1])


MUTANTS = [activations_not_quantized, weight_scale_ignored, float_activation_scale,
           weight_scales_reversed_over_k]

"""Float64 oracle for DeepSeek-V3 W8A8 block FP8 linear (sglang per_token_group_quant_fp8 with
UE8M0 scales + block-scaled GEMM): activations are quantized per token per 128 channels to e4m3 with scale =
the smallest power of two >= max(amax, 1e-10) / 448 (float32), so x / scale is exact, weights carry one float32 scale per 128 x 128 block, out = sum over k blocks of
sx[t, b] * w_scale[b, n // 128] * (xq[t, b] . wq[b, n]), rounded to bf16."""
import ml_dtypes
import numpy as np

BLOCK = 128
FP8_MAX = np.float32(448.0)


def bf16(x):
    return np.asarray(x, np.float64).astype(ml_dtypes.bfloat16).astype(np.float64)


def pow2_ceil(v):
    """Smallest power of two >= v (v > 0), from the float32 exponent: no log rounding."""
    m, e = np.frexp(np.asarray(v, np.float32))
    return np.ldexp(np.float32(1.0), np.where(m == 0.5, e - 1, e)).astype(np.float32)


def quant_act(x):
    """[t, k] bf16 -> e4m3 values [t, k/128, 128] (as float64) and power-of-two scales [t, k/128]."""
    t, k = x.shape
    g = np.asarray(x, np.float32).reshape(t, k // BLOCK, BLOCK)
    s = pow2_ceil(np.maximum(np.abs(g).max(axis=-1), np.float32(1e-10)) / FP8_MAX)
    q = (g / s[..., None]).astype(np.float32).astype(ml_dtypes.float8_e4m3fn).astype(np.float64)
    return q, s.astype(np.float64)


def run(x, w, w_scale):
    xq, sx = quant_act(x)
    wq = np.asarray(w, np.float64)
    n = wq.shape[1]
    out = np.zeros((x.shape[0], n))
    for b in range(xq.shape[1]):
        col_scale = np.repeat(np.asarray(w_scale[b], np.float64), BLOCK)[:n]
        out += (sx[:, b, None] * (xq[:, b] @ wq[b * BLOCK:(b + 1) * BLOCK])) * col_scale[None, :]
    return bf16(out)

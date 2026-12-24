"""NumPy transcriptions of the exact-arithmetic formulas proved in HJSang/tpu-kernel-lean, written from the
Lean source (not from our references), float64, no bf16 rounding (`FOps.exact` casts are the identity).

Each function names the Lean definition or theorem it transcribes, at commit LEAN_COMMIT.
"""
import ml_dtypes
import numpy as np

LEAN_REPO = "https://github.com/HJSang/tpu-kernel-lean"
LEAN_COMMIT = "5de6b08"


def f64(x):
    return np.asarray(x, np.float64)


def rms_norm(x, w, eps):
    """Tensor.rmsNorm (Tensor.lean:235): x / sqrt(mean(x^2) + eps) * w over the last axis.
    Proved equal to the true-on-policy norm kernel by normRow_exact (TrueOnPolicyNorm.lean:171)."""
    x = f64(x)
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * f64(w)


def norm_row(x, w, eps, gemma):
    """TrueOnPolicyNorm.normRow with FOps.exact (TrueOnPolicyNorm.lean:44-59): s * (1 / sqrt(mean(s*s) + eps))
    * (1 + w if gemma else w); the kernel's rmsNorm_correct / rmsNormResidual_correct return it."""
    x = f64(x)
    scale = 1.0 + f64(w) if gemma else f64(w)
    return x * (1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)) * scale


def residual_norm(x, r, w, eps, gemma):
    """rmsNormResidual_correct (TrueOnPolicyNorm.lean:109) with FOps.exact: new residual ro = x + r,
    out = normRow(x + r) (the bf16 rounding of the sum that separates plain from Gemma is the identity here)."""
    ro = f64(x) + f64(r)
    return norm_row(ro, w, eps, gemma), ro


def matmul(a, b):
    """Tensor.matmul (Tensor.lean:212): sum_k a[i, k] * b[k, j]; matmulElem_exact (TrueOnPolicyMatmul.lean:305)."""
    return f64(a) @ f64(b)


def rope_neox(x, cos, sin):
    """Tensor.ropeNeox (Tensor.lean:241): x of width 2h, cos/sin of width h, broadcast over leading axes:
    [x1 * cos - x2 * sin, x2 * cos + x1 * sin]. qkNormRope_exact_correct applies it after rmsNorm."""
    x = f64(x)
    h = x.shape[-1] // 2
    x1, x2 = x[..., :h], x[..., h:]
    return np.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)


def attention_row(scale, q, keys, values):
    """FlashAttention.attentionRow (FlashAttention.lean:73): softmax over the given keys of
    scale * q . K[j], then the weighted sum of V. A mask is the choice of the key set."""
    s = scale * (f64(keys) @ f64(q))
    p = np.exp(s - s.max())
    return (p @ f64(values)) / p.sum()


def router_topk(logits, bias, k, eps, scale):
    """RouterTopk.mathRow (RouterTopk.lean:236 at tpu-kernel-lean 22d1a53, PR 1), equal to the shipped
    router_topk_jax on all three code paths by routerTopk_correct (:752) for every RouterOps. Instantiated
    with float64 arithmetic and the contract's bf16 rounding of the score (`score`, :220); renormalized
    (`renormRow`, :228). rank[e] = #{j : c[j] > c[e] or (c[j] == c[e] and j < e)} (`Before`, `rank`, :51,80):
    equal biased scores go to the lower expert id; ids[i] = the expert of rank i (`atRank`, :135);
    weights = the unbiased scores at those ids."""
    s = (1.0 / (1.0 + np.exp(-f64(logits)))).astype(ml_dtypes.bfloat16).astype(np.float64)
    c = s + f64(bias)[None, :]
    lane = np.arange(c.shape[1])
    ids = np.empty((c.shape[0], k), np.int64)
    for t, row in enumerate(c):
        before = (row[:, None] > row[None, :]) | ((row[:, None] == row[None, :]) & (lane[:, None] < lane[None, :]))
        ids[t] = np.argsort(before.sum(axis=0))[:k]  # ranks are a permutation of 0..E-1
    w = np.take_along_axis(s, ids, axis=-1)
    return w / (w.sum(axis=-1, keepdims=True) + eps) * scale, ids


def block_scaled_mm(a, sa, b, sb, block):
    """BlockScaledMm.blockwise128ScaledMmElem_exact (BlockScaledMm.lean:848, block 128, no bias):
    out[r, c] = sum_j sa[r, j] * sb[j, c] * sum_{k < block} a[r, j*block + k] * b[j*block + k, c]."""
    a, b = f64(a), f64(b)
    out = np.zeros((a.shape[0], b.shape[1]))
    for j in range(a.shape[1] // block):
        out += f64(sa)[:, j, None] * f64(sb)[j][None, :] * (a[:, j * block:(j + 1) * block] @ b[j * block:(j + 1) * block])
    return out

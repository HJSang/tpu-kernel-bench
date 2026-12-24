"""Float64 oracle for a gpt-oss MXFP4 linear as HF runs it: dequantize (_convert_moe_packed_tensors:
low nibble -> even input, high -> odd, FP4_VALUES table, times 2^(scale - 127)), then
out = bf16(bf16(x @ W^T) + bias) (the expert matmul and the bias add each round to bf16)."""
import ml_dtypes
import numpy as np

FP4_VALUES = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                       -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])


def bf16(x):
    return np.asarray(x, np.float64).astype(ml_dtypes.bfloat16).astype(np.float64)


def dequantize(w_blocks, w_scales):
    """[n, groups, 16] uint8 and [n, groups] uint8 -> W [n, 32 * groups] float64 (exact)."""
    b = np.asarray(w_blocks)
    vals = np.empty(b.shape[:-1] + (32,))
    vals[..., 0::2] = FP4_VALUES[b & 0x0F]
    vals[..., 1::2] = FP4_VALUES[b >> 4]
    vals *= np.exp2(np.asarray(w_scales, np.float64) - 127.0)[..., None]
    return vals.reshape(b.shape[0], -1)


def run(x, w_blocks, w_scales, bias):
    w = dequantize(w_blocks, w_scales)
    return bf16(bf16(np.asarray(x, np.float64) @ w.T) + np.asarray(bias, np.float64))

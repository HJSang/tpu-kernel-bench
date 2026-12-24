"""Activations ~N(0, 1); weights N(0, 1/k) quantized to MXFP4 the OCP MX way: per group of 32 inputs,
shared exponent e = floor(log2(amax)) - 2 (stored as e + 127), each value rounded to the nearest e2m1 value
of w / 2^e (clipped to +-6), two values per byte (low nibble = even input)."""
import numpy as np

FP4 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], np.float32)


def make_inputs(axes, rng):
    t, k, n, groups = axes["tokens"], axes["k"], axes["n"], axes["groups"]
    assert k == 32 * groups
    if (t, k, n) == (64, 2880, 160):
        # One active coordinate per row. Probe both nibble positions in the first and last groups.
        code = np.arange(16, dtype=np.uint8)
        packed = code | ((15 - code) << 4)
        blocks = np.tile(packed, (n, groups, 1))
        blocks[:, -1] = packed[::-1]
        x = np.zeros((t, k), np.float32)
        active = np.r_[0:32, k - 32:k]
        x[np.arange(t), rng.permutation(active)] = 1
        scales = rng.integers(125, 130, size=(n, groups), dtype=np.uint8)
        scales[:, -1] = 125 + (scales[:, 0] - 125 + 1) % 5
        return {
            "x": x.astype("bfloat16"),
            "w_blocks": blocks,
            "w_scales": scales,
            "bias": np.zeros(n, dtype="bfloat16"),
        }
    w = (rng.standard_normal((n, groups, 32), dtype=np.float32) * np.float32(k ** -0.5))
    exp = np.floor(np.log2(np.abs(w).max(axis=-1))) - 2                     # [n, groups]
    v = w / np.exp2(exp)[..., None]
    mag = np.abs(FP4[None, None, None, :] - np.abs(v)[..., None]).argmin(axis=-1)   # nearest |value| index
    code = (mag + 8 * (v < 0)).astype(np.uint8)                              # sign bit is code bit 3
    blocks = code[..., 0::2] | (code[..., 1::2] << 4)
    return {
        "x": rng.standard_normal((t, k), dtype=np.float32).astype("bfloat16"),
        "w_blocks": blocks.astype(np.uint8),
        "w_scales": (exp + 127).astype(np.uint8),
        "bias": (0.1 * rng.standard_normal(n, dtype=np.float32)).astype("bfloat16"),
    }

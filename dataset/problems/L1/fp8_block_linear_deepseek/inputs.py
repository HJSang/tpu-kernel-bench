"""Unit activations (one token with a 50x outlier), and weights N(0, 1/k) quantized to e4m3 with one
float32 scale per 128 x 128 block (scale = block amax / 448), the DeepSeek-V3 checkpoint format."""
import ml_dtypes
import numpy as np

BLOCK = 128
FP8_MAX = 448.0


def make_inputs(axes, rng):
    t, k, n = axes["tokens"], axes["k"], axes["n"]
    kb, nb = axes["k_blocks"], axes["n_blocks"]
    assert k == kb * BLOCK and nb == -(-n // BLOCK)
    x = rng.standard_normal((t, k), dtype=np.float32)
    x[t // 2] *= 50.0  # per-token activation scales must matter
    w = rng.standard_normal((k, n), dtype=np.float32) * np.float32(k ** -0.5)
    padded = np.zeros((k, nb * BLOCK), np.float32)
    padded[:, :n] = w
    blocks = padded.reshape(kb, BLOCK, nb, BLOCK)
    scale = (np.abs(blocks).max(axis=(1, 3)) / np.float32(FP8_MAX)).astype(np.float32)
    q = (blocks / scale[:, None, :, None]).reshape(k, nb * BLOCK)[:, :n]
    return {"x": x.astype("bfloat16"), "w": q.astype(ml_dtypes.float8_e4m3fn), "w_scale": scale}

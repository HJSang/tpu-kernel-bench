"""Float64 oracle for the interleaved, clamped gpt-oss expert activation."""
import ml_dtypes
import numpy as np

ALPHA = 1.702
LIMIT = 7.0


def bf16(x):
    return np.asarray(x, np.float64).astype(ml_dtypes.bfloat16).astype(np.float64)


def activate(gate_up, layout="interleaved", clamp=True, plus_one=True):
    gate_up = np.asarray(gate_up, np.float64)
    if layout == "interleaved":
        gate, up = gate_up[..., ::2], gate_up[..., 1::2]
    else:
        gate, up = np.split(gate_up, 2, axis=-1)
    if clamp:
        gate = np.minimum(gate, LIMIT)
        up = np.clip(up, -LIMIT, LIMIT)
    sigmoid = bf16(1 / (1 + np.exp(-bf16(ALPHA * gate))))
    glu = bf16(gate * sigmoid)
    up = bf16(up + 1) if plus_one else up
    return bf16(up * glu)


def run(gate_up):
    out = np.empty((gate_up.shape[0], gate_up.shape[1] // 2), dtype=np.float64)
    for start in range(0, gate_up.shape[0], 2048):
        stop = min(start + 2048, gate_up.shape[0])
        out[start:stop] = activate(gate_up[start:stop])
    return out

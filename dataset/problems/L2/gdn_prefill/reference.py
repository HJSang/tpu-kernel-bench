"""Float64 sequential oracle for Qwen3.5 Gated DeltaNet, with repeat-interleave grouped heads."""
import ml_dtypes
import numpy as np

EPS = 1e-6


def bf16(x):
    return np.asarray(x, np.float64).astype(ml_dtypes.bfloat16).astype(np.float64)


def l2norm(x):
    return x / np.sqrt(np.sum(x * x, axis=-1, keepdims=True) + EPS)


def _run(q, k, v, beta, g, initial_state, use_decay=True, read_after_update=True, tile_heads=False):
    if tile_heads:
        q = np.tile(np.asarray(q, np.float64), (1, 1, 3, 1))
        k = np.tile(np.asarray(k, np.float64), (1, 1, 3, 1))
    else:
        q = np.repeat(np.asarray(q, np.float64), 3, axis=2)
        k = np.repeat(np.asarray(k, np.float64), 3, axis=2)
    q = l2norm(q) / np.sqrt(128.0)
    k = l2norm(k)
    v, beta, g = (np.asarray(x, np.float64) for x in (v, beta, g))
    state = np.array(initial_state, dtype=np.float64, copy=True)
    out = np.empty_like(v)
    for t in range(v.shape[1]):
        if use_decay:
            state *= np.exp(g[:, t])[..., None, None]
        prediction = np.einsum("bhk,bhkv->bhv", k[:, t], state)
        if not read_after_update:
            out[:, t] = np.einsum("bhk,bhkv->bhv", q[:, t], state)
        delta = (v[:, t] - prediction) * beta[:, t, :, None]
        state += k[:, t, :, :, None] * delta[:, :, None, :]
        if read_after_update:
            out[:, t] = np.einsum("bhk,bhkv->bhv", q[:, t], state)
    return bf16(out), state


def run(q, k, v, beta, g, initial_state):
    return _run(q, k, v, beta, g, initial_state)

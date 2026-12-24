"""Unit-scale activations and valid routing, with an optional hotspot on experts 0 through 7."""
import numpy as np


def make_inputs(axes, rng):
    t, h, i = axes["tokens"], axes["hidden"], axes["intermediate"]
    experts, k = axes["experts"], axes["top_k"]
    assert axes["gate_up"] == 2 * i and k <= experts

    def normal(shape, std):
        return (rng.standard_normal(shape, dtype=np.float32) * np.float32(std)).astype("bfloat16")

    ids = np.argsort(rng.random((t, experts)), axis=1)[:, :k].astype(np.int32)
    if axes.get("skewed", False):
        ids[:t // 2] = np.arange(k, dtype=np.int32)[None, :]
    weights = rng.random((t, k), dtype=np.float32) + np.float32(0.05)
    weights /= weights.sum(axis=1, keepdims=True)
    weights = -np.sort(-weights, axis=1)

    return {
        "x": normal((t, h), 1.0),
        "topk_ids": ids,
        "topk_weights": weights.astype("bfloat16").astype(np.float32),  # HF casts router weights to bf16
        "w_gate_up": normal((experts, h, 2 * i), h ** -0.5),
        "w_down": normal((experts, i, h), i ** -0.5),
    }

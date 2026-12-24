"""Deterministic BF16 MoE inputs with explicit routing distributions."""
import numpy as np


def make_inputs(axes, rng):
    tokens = axes["tokens"]
    hidden = axes["hidden"]
    experts = axes["experts"]
    intermediate = axes["intermediate"]
    routing = axes["routing"]

    # Fan-in scaling keeps outputs near unit size; with 0.1-scaled inputs they were about 0.002, so an
    # all-zero output passed the tolerance.
    x = rng.standard_normal((tokens, hidden), dtype=np.float32).astype("bfloat16")
    w1 = (rng.standard_normal(
        (experts, hidden, 2 * intermediate), dtype=np.float32
    ) / np.sqrt(hidden)).astype("bfloat16")
    w2 = (rng.standard_normal(
        (experts, intermediate, hidden), dtype=np.float32
    ) / np.sqrt(intermediate)).astype("bfloat16")
    gating = rng.standard_normal((tokens, experts), dtype=np.float32)
    if routing == "near_tie":
        # Distinct scores avoid making arbitrary exact-tie ordering part of the
        # contract, while still exercising selections near the top-k cutoff.
        gating *= 0.001
    elif routing == "skewed":
        gating[:, : max(1, experts // 4)] += 1.5
    elif routing != "random":
        raise ValueError(f"unknown routing distribution: {routing}")
    return {"x": x, "w1": w1, "w2": w2, "gating": gating}

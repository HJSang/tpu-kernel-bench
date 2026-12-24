"""Unit normal q, k, v; or, for the window-edge workload, uniform attention over a spiky v."""
import numpy as np

SPIKES = (0, 50)


def make_inputs(axes, rng):
    b, t, h, kv, d = axes["batch"], axes["tokens"], axes["q_heads"], axes["kv_heads"], axes["head_dim"]

    def normal(shape):
        return rng.standard_normal(shape, dtype=np.float32).astype("bfloat16")

    q, k, v = normal((b, t, h, d)), normal((b, t, kv, d)), normal((b, t, kv, d))
    if axes.get("uniform_spikes"):  # every score equal: output = mean of v over the window
        q = np.zeros_like(q)
        v = np.zeros_like(v)
        v[:, list(SPIKES)] = 64.0
    return {"q": q, "k": k, "v": v}

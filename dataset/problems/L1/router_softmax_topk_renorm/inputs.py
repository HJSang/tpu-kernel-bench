"""Router logits with moderate spread, making every selected expert carry weight and near-ties rare."""
import numpy as np


def make_inputs(axes, rng):
    shape = (axes["tokens"], axes["experts"])
    return {"logits": (rng.standard_normal(shape, dtype=np.float32) * np.float32(1.5)).astype("bfloat16").astype(np.float32)}

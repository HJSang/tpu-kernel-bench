"""Wide gate/up inputs exercise both clamp branches."""
import numpy as np


def make_inputs(axes, rng):
    shape = (axes["rows"], 5760)
    return {"gate_up": (4 * rng.standard_normal(shape, dtype=np.float32)).astype("bfloat16")}

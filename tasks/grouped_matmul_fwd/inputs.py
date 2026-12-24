"""Standard-normal matrices and deterministic, valid contiguous group sizes."""
import numpy as np


def make_inputs(axes, rng):
    m, k, n, num_groups = (axes[d] for d in ("m", "k", "n", "num_groups"))
    lhs = rng.standard_normal((m, k), dtype=np.float32).astype("bfloat16")
    rhs = rng.standard_normal((num_groups, k, n), dtype=np.float32).astype("bfloat16")

    weights = np.arange(1, num_groups + 1, dtype=np.int64)
    if m == 128 and num_groups == 4:
        weights = np.array([0, 1, 0, 3], dtype=np.int64)
    group_sizes = ((weights * m) // weights.sum()).astype(np.int32)
    group_sizes[-1] += np.int32(m - int(group_sizes.sum(dtype=np.int64)))
    return {"lhs": lhs, "rhs": rhs, "group_sizes": group_sizes}

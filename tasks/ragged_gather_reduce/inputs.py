"""Deterministic MoE expert outputs, routes, weights, and validity masks."""

import numpy as np


def make_inputs(axes, rng):
    num_tokens = axes["num_tokens"]
    routes_per_token = axes["routes_per_token"]
    hidden_size = axes["hidden_size"]
    num_rows = axes["num_rows"]
    addressable_rows = axes.get("addressable_rows", num_rows)
    if not 0 < addressable_rows <= num_rows:
        raise ValueError("addressable_rows must be in [1, num_rows]")

    shape = (num_tokens, routes_per_token)
    indices = rng.integers(
        0, addressable_rows, size=shape, dtype=np.int32
    )
    if axes.get("force_duplicates", False):
        if routes_per_token < 2:
            raise ValueError("forced duplicate routes require top-k >= 2")
        indices[:, 1] = indices[:, 0]

    valid_mode = axes["valid_mode"]
    if valid_mode == "all":
        valid = np.ones(shape, dtype=np.bool_)
    elif valid_mode in ("mixed", "random"):
        valid = rng.random(shape) < 0.7
        if valid_mode == "mixed":
            valid[0] = False  # A destination with no valid route.
            valid[1] = True   # Includes both copies of the duplicate index.
    elif valid_mode == "uneven_pairs":
        if routes_per_token < 3:
            raise ValueError("uneven_pairs requires top-k >= 3")
        valid = np.zeros(shape, dtype=np.bool_)
        valid[0::2, :3] = True
        valid[1::2, :1] = True
    else:
        raise ValueError(f"unknown valid_mode: {valid_mode}")

    x = rng.standard_normal(
        (num_rows, hidden_size), dtype=np.float32
    ).astype("bfloat16")
    topk_weights = (
        0.125 + 0.75 * rng.random(shape, dtype=np.float32)
    ).astype("bfloat16")
    return {
        "x": x,
        "indices": indices,
        "topk_weights": topk_weights,
        "valid_rows_mask": valid,
    }

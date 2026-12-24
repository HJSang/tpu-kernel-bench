"""Qwen3-4B synthetic weights, activations and cache inputs for both phases."""

import numpy as np

from dataset.problems.L3.qwen3_4b_layer_decode.inputs import make_inputs as decode_inputs


def make_inputs(axes, rng):
    if "tokens" not in axes:
        return decode_inputs(axes, rng)
    n = axes["tokens"]
    # Reuse the same generator for n activation rows and the model weights, without a KV cache.
    data = decode_inputs(dict(axes, batch=n, capacity=0, seq_lens=[0] * n), rng)
    del data["k_cache"], data["v_cache"]
    data["seq_lens"] = np.arange(n, dtype=np.int32)
    return data

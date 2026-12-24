"""Deterministic variable-length KDA training inputs and cotangents."""
import numpy as np


def make_inputs(axes, rng):
    heads = axes["heads"]
    batch = axes["batch"]
    time = axes["time"]
    key_dim = axes["key_dim"]
    value_dim = axes["value_dim"]
    segments = axes["segments"]
    lengths = axes["lengths"]
    if len(lengths) != batch or any(len(row) > segments for row in lengths):
        raise ValueError("lengths must fit [batch, segments]")
    if any(sum(row) > time for row in lengths):
        raise ValueError("segment lengths exceed the time axis")

    def bf16(shape, scale=1.0):
        return (scale * rng.standard_normal(shape, dtype=np.float32)).astype("bfloat16")

    segment_ids = np.zeros((batch, time), dtype=np.int32)
    for b, row in enumerate(lengths):
        start = 0
        for segment, length in enumerate(row, start=1):
            segment_ids[b, start : start + length] = segment
            start += length

    return {
        "query": bf16((heads, batch, time, key_dim), 0.5),
        "key": bf16((heads, batch, time, key_dim), 0.5),
        "value": bf16((heads, batch, time, value_dim)),
        "gate": bf16((heads, batch, time, key_dim), 0.5),
        # Sigmoid gives the post-activation delta-rule learning rate in (0, 1).
        "beta": (1.0 / (1.0 + np.exp(-rng.standard_normal(
            (heads, batch, time), dtype=np.float32
        )))).astype("bfloat16"),
        "initial_state": (0.02 * rng.standard_normal(
            (batch, segments, heads, key_dim, value_dim), dtype=np.float32
        )),
        "a_log": np.log(np.linspace(0.5, 1.5, heads, dtype=np.float32)),
        "delta_time_bias": np.linspace(-0.2, 0.2, heads * key_dim, dtype=np.float32),
        "segment_ids": segment_ids,
        "dout": bf16((heads, batch, time, value_dim)),
        "dfinal_state": (0.02 * rng.standard_normal(
            (batch, segments, heads, key_dim, value_dim), dtype=np.float32
        )),
    }

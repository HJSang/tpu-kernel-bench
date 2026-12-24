"""Unit-scale activations, fan-in-scaled weights, zero-centered decoder norms, and live recurrent states."""
import numpy as np


def make_inputs(axes, rng):
    batch = axes["batch"]

    def normal(shape, std=1.0):
        return (rng.standard_normal(shape, dtype=np.float32) * np.float32(std)).astype("bfloat16")

    def weight(fan_in, fan_out):
        return normal((fan_in, fan_out), fan_in ** -0.5)

    return {
        "hidden": normal((batch, 5120)),
        "conv_state": normal((batch, 3, 10240)).astype(np.float32),
        "rec_state": (0.05 * rng.standard_normal((batch, 48, 128, 128), dtype=np.float32)).astype(np.float32),
        "input_norm": normal(5120, 0.1),
        "post_norm": normal(5120, 0.1),
        "w_qkv": weight(5120, 10240),
        "w_z": weight(5120, 6144),
        "w_b": weight(5120, 48),
        "w_a": weight(5120, 48),
        "conv_w": normal((10240, 4), 0.5),
        "a_log": np.log(rng.uniform(0.5, 1.5, size=48)).astype("bfloat16"),
        "dt_bias": (1.0 + 0.1 * rng.standard_normal(48, dtype=np.float32)).astype("bfloat16"),
        "o_norm": (1.0 + 0.1 * rng.standard_normal(128, dtype=np.float32)).astype("bfloat16"),
        "w_out": weight(6144, 5120),
        "w_gate": weight(5120, 17408),
        "w_up": weight(5120, 17408),
        "w_down": weight(17408, 5120),
    }

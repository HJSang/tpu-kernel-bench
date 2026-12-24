"""Unit-scale activations, fan-in-scaled weights, and near-zero Gemma (1+w) norm parameters."""
import numpy as np


def make_inputs(axes, rng):
    batch, tokens = axes["batch"], axes["tokens"]

    def normal(shape, std=1.0):
        return (rng.standard_normal(shape, dtype=np.float32) * np.float32(std)).astype("bfloat16")

    def weight(fan_in, fan_out):
        return normal((fan_in, fan_out), fan_in ** -0.5)

    def norm(size):
        return normal((size,), 0.1)

    return {
        "x": normal((batch, tokens, 5376)),
        "input_norm": norm(5376), "post_attention_norm": norm(5376),
        "pre_ffn_norm": norm(5376), "post_ffn_norm": norm(5376),
        "q_norm": norm(128), "k_norm": norm(128),
        "wq": weight(5376, 4096), "wk": weight(5376, 2048), "wv": weight(5376, 2048),
        "wo": weight(4096, 5376), "w_gate": weight(5376, 21504),
        "w_up": weight(5376, 21504), "w_down": weight(21504, 5376),
    }

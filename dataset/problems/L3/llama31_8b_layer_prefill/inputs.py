"""Unit-scale activations, N(0, 1/fan_in) weights, and near-one RMSNorm weights."""
import numpy as np


def make_inputs(axes, rng):
    batch, tokens = axes["batch"], axes["tokens"]
    hidden, intermediate = axes["hidden"], axes["intermediate"]
    q_dim, kv_dim = axes["q_dim"], axes["kv_dim"]

    def normal(shape, std=1.0):
        return (rng.standard_normal(shape, dtype=np.float32) * np.float32(std)).astype("bfloat16")

    def weight(fan_in, fan_out):
        return normal((fan_in, fan_out), fan_in ** -0.5)

    def norm_weight(size):
        return (1.0 + 0.1 * rng.standard_normal(size, dtype=np.float32)).astype("bfloat16")

    return {
        "x": normal((batch, tokens, hidden)),
        "attn_norm": norm_weight(hidden), "ffn_norm": norm_weight(hidden),
        "wq": weight(hidden, q_dim), "wk": weight(hidden, kv_dim), "wv": weight(hidden, kv_dim),
        "wo": weight(q_dim, hidden), "w_gate": weight(hidden, intermediate),
        "w_up": weight(hidden, intermediate), "w_down": weight(intermediate, hidden),
    }

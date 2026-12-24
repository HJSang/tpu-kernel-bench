"""Random gpt-oss weights; expert arrays are the BF16 dequantized form, with poisoned unused cache slots."""
import numpy as np

POISON = 300.0


def make_inputs(axes, rng):
    batch, capacity = axes["batch"], axes["capacity"]
    seq_lens = np.asarray(axes["seq_lens"], dtype=np.int32)
    assert seq_lens.shape == (batch,) and np.all((0 <= seq_lens) & (seq_lens <= capacity))

    def normal(shape, std=1.0):
        return (rng.standard_normal(shape, dtype=np.float32) * np.float32(std)).astype("bfloat16")

    def weight(fan_in, fan_out):
        return normal((fan_in, fan_out), fan_in ** -0.5)

    def expert_weight(fan_in, fan_out):
        # Generate one expert at a time rather than holding a 2 GB float32 temporary.
        out = np.empty((32, fan_in, fan_out), dtype="bfloat16")
        for expert in range(32):
            out[expert] = normal((fan_in, fan_out), fan_in ** -0.5)
        return out

    def norm(size):
        return (1.0 + 0.1 * rng.standard_normal(size, dtype=np.float32)).astype(np.float32)

    k_cache = normal((batch, capacity, 8, 64))
    v_cache = normal((batch, capacity, 8, 64))
    unused = np.arange(capacity)[None, :] >= seq_lens[:, None]
    k_cache[unused], v_cache[unused] = POISON, POISON
    return {
        "x": normal((batch, 2880)), "seq_lens": seq_lens,
        "k_cache": k_cache, "v_cache": v_cache,
        "input_norm": norm(2880), "post_attention_norm": norm(2880),
        "wq": weight(2880, 4096), "bq": normal((4096,), 2880 ** -0.5),
        "wk": weight(2880, 512), "bk": normal((512,), 2880 ** -0.5),
        "wv": weight(2880, 512), "bv": normal((512,), 2880 ** -0.5),
        "sinks": normal((64,)), "wo": weight(4096, 2880), "bo": normal((2880,), 4096 ** -0.5),
        "router_weight": weight(2880, 32), "router_bias": normal((32,), 2880 ** -0.5),
        "w_gate_up": expert_weight(2880, 5760), "b_gate_up": normal((32, 5760), 2880 ** -0.5),
        "w_down": expert_weight(2880, 2880), "b_down": normal((32, 2880), 2880 ** -0.5),
    }

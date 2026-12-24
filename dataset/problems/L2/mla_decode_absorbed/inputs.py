"""Normal MLA activations/weights, variable valid lengths, and poison in every unused cache slot."""
import numpy as np

POISON = 300.0


def make_inputs(axes, rng):
    batch, capacity = axes["batch"], axes["capacity"]

    def normal(shape, std=1.0):
        return (rng.standard_normal(shape, dtype=np.float32) * np.float32(std)).astype("bfloat16")

    if batch == 2 and capacity == 64:
        seq_lens = np.array([1, 37], dtype=np.int32)
    else:
        seq_lens = (1 + (capacity // 3 + 197 * np.arange(batch)) % capacity).astype(np.int32)
        seq_lens[0] = capacity
        seq_lens[-1] = capacity - 1
    c_kv = normal((batch, capacity, 512))
    k_pe = normal((batch, capacity, 64))
    poison = np.arange(capacity)[None, :] >= seq_lens[:, None]
    c_kv[poison] = POISON
    k_pe[poison] = POISON
    return {
        "q_nope": normal((batch, 128, 128)),
        "q_pe": normal((batch, 128, 64)),
        "w_uk": normal((128, 128, 512), 512 ** -0.5),
        "w_uv": normal((128, 512, 128), 512 ** -0.5),
        "c_kv": c_kv,
        "k_pe": k_pe,
        "seq_lens": seq_lens,
    }

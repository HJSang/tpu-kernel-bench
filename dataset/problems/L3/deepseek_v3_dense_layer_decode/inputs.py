"""DeepSeek dense-layer weights and poisoned compressed-KV / positional caches."""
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

    def norm(size):
        return normal((size,), 0.1) + np.asarray(1.0, dtype="bfloat16")

    c_cache = normal((batch, capacity, 512))
    pe_cache = normal((batch, capacity, 64))
    unused = np.arange(capacity)[None, :] >= seq_lens[:, None]
    c_cache[unused], pe_cache[unused] = POISON, POISON
    return {
        "x": normal((batch, 7168)), "seq_lens": seq_lens,
        "c_kv_cache": c_cache, "k_pe_cache": pe_cache,
        "input_norm": norm(7168), "post_attention_norm": norm(7168),
        "w_qa": weight(7168, 1536), "q_norm": norm(1536), "w_qb": weight(1536, 24576),
        "w_kva": weight(7168, 576), "kv_norm": norm(512), "w_kvb": weight(512, 32768),
        "wo": weight(16384, 7168), "w_gate": weight(7168, 18432),
        "w_up": weight(7168, 18432), "w_down": weight(18432, 7168),
    }

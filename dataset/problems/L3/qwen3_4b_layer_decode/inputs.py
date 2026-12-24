"""Unit-scale activations and weights, near-one norms, and poisoned unused KV slots."""
import numpy as np

POISON = 300.0


def make_inputs(axes, rng):
    batch, capacity = axes["batch"], axes["capacity"]
    hidden, intermediate = axes["hidden"], axes["intermediate"]
    q_dim, kv_dim = axes["q_dim"], axes["kv_dim"]
    kv_heads, dim = axes["kv_heads"], axes["head_dim"]
    seq_lens = np.asarray(axes["seq_lens"], dtype=np.int32)
    assert seq_lens.shape == (batch,) and np.all((0 <= seq_lens) & (seq_lens <= capacity))

    def normal(shape, std=1.0):
        return (rng.standard_normal(shape, dtype=np.float32) * np.float32(std)).astype("bfloat16")

    def weight(fan_in, fan_out):
        return normal((fan_in, fan_out), fan_in ** -0.5)

    def norm_weight(size):
        return (1.0 + 0.1 * rng.standard_normal(size, dtype=np.float32)).astype("bfloat16")

    cache_shape = (batch, capacity, kv_heads, dim)
    k_cache, v_cache = normal(cache_shape), normal(cache_shape)
    unused = np.arange(capacity)[None, :] >= seq_lens[:, None]
    k_cache[unused] = POISON
    v_cache[unused] = POISON
    return {
        "x": normal((batch, hidden)), "seq_lens": seq_lens,
        "k_cache": k_cache, "v_cache": v_cache,
        "attn_norm": norm_weight(hidden), "ffn_norm": norm_weight(hidden),
        "q_norm": norm_weight(dim), "k_norm": norm_weight(dim),
        "wq": weight(hidden, q_dim), "wk": weight(hidden, kv_dim), "wv": weight(hidden, kv_dim),
        "wo": weight(q_dim, hidden), "w_gate": weight(hidden, intermediate),
        "w_up": weight(hidden, intermediate), "w_down": weight(intermediate, hidden),
    }

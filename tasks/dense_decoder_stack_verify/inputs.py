"""Random dense-decoder weights with an LM head, Q verify rows per request, poisoned unused cache slots."""
import numpy as np

POISON = 300.0


def make_inputs(axes, rng):
    layers, batch, capacity, rows = axes["layers"], axes["batch"], axes["capacity"], axes["rows"]
    hidden, intermediate, vocab = axes["hidden"], axes["intermediate"], axes["vocab"]
    q_heads, kv_heads, head_dim = axes["q_heads"], axes["kv_heads"], axes["head_dim"]
    seq_lens = np.asarray(axes["seq_lens"], dtype=np.int32)
    assert seq_lens.shape == (batch,) and np.all((0 <= seq_lens) & (seq_lens <= capacity))
    assert q_heads % kv_heads == 0 and rows >= 1

    def normal(shape, scale=1.0):
        return (rng.standard_normal(shape, dtype=np.float32) * np.float32(scale)).astype("bfloat16")

    def weight(fan_in, fan_out):
        return normal((layers, fan_in, fan_out), fan_in ** -0.5)

    def norm_weight(shape):
        return (1.0 + 0.1 * rng.standard_normal(shape, dtype=np.float32)).astype(np.float32)

    cache_shape = (layers, batch, capacity, kv_heads, head_dim)
    k_cache, v_cache = normal(cache_shape), normal(cache_shape)
    unused = np.arange(capacity)[None, :] >= seq_lens[:, None]
    k_cache[:, unused] = POISON
    v_cache[:, unused] = POISON

    return {
        "x": normal((batch, rows, hidden)),
        "seq_lens": seq_lens,
        "k_cache": k_cache,
        "v_cache": v_cache,
        "attn_norm": norm_weight((layers, hidden)),
        "ffn_norm": norm_weight((layers, hidden)),
        "final_norm": norm_weight((hidden,)),
        "wq": weight(hidden, q_heads * head_dim),
        "wk": weight(hidden, kv_heads * head_dim),
        "wv": weight(hidden, kv_heads * head_dim),
        "wo": weight(q_heads * head_dim, hidden),
        "w_gate": weight(hidden, intermediate),
        "w_up": weight(hidden, intermediate),
        "w_down": weight(intermediate, hidden),
        "lm_head": normal((hidden, vocab), hidden ** -0.5),
    }

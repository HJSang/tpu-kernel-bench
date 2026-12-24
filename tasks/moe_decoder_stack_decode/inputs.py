"""Random Qwen3-MoE-style weights and a KV cache with poisoned unused slots."""
import numpy as np

POISON = 300.0
# Moderate spread, so every one of the top-k experts carries real weight and skipping one fails the check.
ROUTER_LOGIT_STD = 1.5


def make_inputs(axes, rng):
    layers, batch, capacity = axes["layers"], axes["batch"], axes["capacity"]
    hidden, intermediate = axes["hidden"], axes["intermediate"]
    q_heads, kv_heads, head_dim = axes["q_heads"], axes["kv_heads"], axes["head_dim"]
    experts, top_k = axes["experts"], axes["top_k"]
    seq_lens = np.asarray(axes["seq_lens"], dtype=np.int32)
    assert seq_lens.shape == (batch,) and np.all((0 <= seq_lens) & (seq_lens <= capacity))
    assert q_heads % kv_heads == 0 and 0 < top_k <= experts

    def normal(shape, scale=1.0):
        return (rng.standard_normal(shape, dtype=np.float32) * np.float32(scale)).astype("bfloat16")

    def norm_weight(shape):
        return (1.0 + 0.1 * rng.standard_normal(shape, dtype=np.float32)).astype(np.float32)

    cache_shape = (layers, batch, capacity, kv_heads, head_dim)
    k_cache, v_cache = normal(cache_shape), normal(cache_shape)
    unused = np.arange(capacity)[None, :] >= seq_lens[:, None]
    k_cache[:, unused] = POISON
    v_cache[:, unused] = POISON

    return {
        "x": normal((batch, hidden)),
        "seq_lens": seq_lens,
        "topk_slots": np.arange(top_k, dtype=np.int32),  # its length is k
        "k_cache": k_cache,
        "v_cache": v_cache,
        "attn_norm": norm_weight((layers, hidden)),
        "ffn_norm": norm_weight((layers, hidden)),
        "final_norm": norm_weight((hidden,)),
        "q_norm": norm_weight((layers, head_dim)),
        "k_norm": norm_weight((layers, head_dim)),
        "wq": normal((layers, hidden, q_heads * head_dim), hidden ** -0.5),
        "wk": normal((layers, hidden, kv_heads * head_dim), hidden ** -0.5),
        "wv": normal((layers, hidden, kv_heads * head_dim), hidden ** -0.5),
        "wo": normal((layers, q_heads * head_dim, hidden), (q_heads * head_dim) ** -0.5),
        "w_router": normal((layers, hidden, experts), ROUTER_LOGIT_STD * hidden ** -0.5),
        "w_gate": normal((layers, experts, hidden, intermediate), hidden ** -0.5),
        "w_up": normal((layers, experts, hidden, intermediate), hidden ** -0.5),
        "w_down": normal((layers, experts, intermediate, hidden), intermediate ** -0.5),
    }

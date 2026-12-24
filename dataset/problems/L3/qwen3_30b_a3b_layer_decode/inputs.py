"""Unit-scale Qwen3-MoE layer inputs with valid cache prefixes and poisoned unused slots."""
import numpy as np

POISON = 300.0
ROUTER_LOGIT_STD = 1.5


def make_inputs(axes, rng):
    b, capacity, h = axes["batch"], axes["capacity"], axes["hidden"]
    kv_heads, d = axes["kv_heads"], axes["head_dim"]
    experts, i = axes["experts"], axes["intermediate"]
    seq_lens = np.asarray(axes["seq_lens"], dtype=np.int32)
    assert seq_lens.shape == (b,) and np.all((0 <= seq_lens) & (seq_lens <= capacity))
    assert axes["gate_up"] == 2 * i and axes["q_dim"] == 32 * d and axes["kv_dim"] == kv_heads * d

    def normal(shape, std=1.0):
        return (rng.standard_normal(shape, dtype=np.float32) * np.float32(std)).astype("bfloat16")

    def norm_weight(shape):
        return (1.0 + 0.1 * rng.standard_normal(shape, dtype=np.float32)).astype("bfloat16")

    cache_shape = (b, capacity, kv_heads, d)
    k_cache, v_cache = normal(cache_shape), normal(cache_shape)
    unused = np.arange(capacity)[None, :] >= seq_lens[:, None]
    k_cache[unused] = POISON
    v_cache[unused] = POISON

    return {
        "x": normal((b, h)),
        "seq_lens": seq_lens,
        "k_cache": k_cache,
        "v_cache": v_cache,
        "attn_norm": norm_weight((h,)),
        "ffn_norm": norm_weight((h,)),
        "q_norm": norm_weight((d,)),
        "k_norm": norm_weight((d,)),
        "wq": normal((h, axes["q_dim"]), h ** -0.5),
        "wk": normal((h, axes["kv_dim"]), h ** -0.5),
        "wv": normal((h, axes["kv_dim"]), h ** -0.5),
        "wo": normal((axes["q_dim"], h), axes["q_dim"] ** -0.5),
        "w_router": normal((h, experts), ROUTER_LOGIT_STD * h ** -0.5),
        "w_gate_up": normal((experts, h, 2 * i), h ** -0.5),
        "w_down": normal((experts, i, h), i ** -0.5),
    }

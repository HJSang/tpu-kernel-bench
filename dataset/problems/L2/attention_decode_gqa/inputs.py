"""Normal Q/K/V, uneven valid lengths, and POISON in every invalid cache slot."""
import numpy as np

POISON = 300.0


def make_inputs(axes, rng):
    b, capacity = axes["batch"], axes["capacity"]
    heads, kv_heads, dim = axes["q_heads"], axes["kv_heads"], axes["head_dim"]
    if b == 3 and capacity == 37:
        lengths = np.array([2, 17, 37], dtype=np.int32)
    elif b == 8 and capacity == 8192:
        lengths = np.array([2, 127, 511, 1023, 2048, 4095, 8191, 8192], dtype=np.int32)
    else:
        lengths = np.linspace(2, capacity, b, dtype=np.int32)
        rng.shuffle(lengths)
    q = rng.standard_normal((b, heads, dim), dtype=np.float32).astype("bfloat16")
    k = rng.standard_normal((b, capacity, kv_heads, dim), dtype=np.float32).astype("bfloat16")
    v = rng.standard_normal((b, capacity, kv_heads, dim), dtype=np.float32).astype("bfloat16")
    for i, length in enumerate(lengths):
        k[i, length:] = POISON
        v[i, length:] = POISON
    return {"q": q, "k_cache": k, "v_cache": v, "seq_lens": lengths}

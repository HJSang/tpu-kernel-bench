"""Random hybrid-stack weights, live GDN states, and a KV cache with poisoned unused slots."""
import numpy as np

POISON = 300.0
ATTENTION_EVERY = 4
STATE_STD = 0.05


def make_inputs(axes, rng):
    layers, batch, capacity = axes["layers"], axes["batch"], axes["capacity"]
    hidden, intermediate = axes["hidden"], axes["intermediate"]
    q_heads, kv_heads, head_dim = axes["q_heads"], axes["kv_heads"], axes["head_dim"]
    nkq, nv, dk, dv = axes["gdn_kq_heads"], axes["gdn_v_heads"], axes["gdn_k_dim"], axes["gdn_v_dim"]
    seq_lens = np.asarray(axes["seq_lens"], dtype=np.int32)
    assert layers % ATTENTION_EVERY == 0 and nv % nkq == 0 and q_heads % kv_heads == 0
    assert seq_lens.shape == (batch,) and np.all((0 <= seq_lens) & (seq_lens <= capacity))
    n_attn = layers // ATTENTION_EVERY
    n_gdn = layers - n_attn
    conv_dim = 2 * nkq * dk + nv * dv
    assert (axes["attn_layers"], axes["gdn_layers"], axes["conv_dim"]) == (n_attn, n_gdn, conv_dim)

    def normal(shape, scale=1.0, dtype="bfloat16"):
        return (rng.standard_normal(shape, dtype=np.float32) * np.float32(scale)).astype(dtype)

    def weight(n, fan_in, fan_out):
        return normal((n, fan_in, fan_out), fan_in ** -0.5)

    def norm_weight(shape):
        return (1.0 + 0.1 * rng.standard_normal(shape, dtype=np.float32)).astype(np.float32)

    cache_shape = (n_attn, batch, capacity, kv_heads, head_dim)
    k_cache, v_cache = normal(cache_shape), normal(cache_shape)
    unused = np.arange(capacity)[None, :] >= seq_lens[:, None]
    k_cache[:, unused] = POISON
    v_cache[:, unused] = POISON

    return {
        "x": normal((batch, hidden)),
        "seq_lens": seq_lens,
        "k_cache": k_cache,
        "v_cache": v_cache,
        "conv_state": normal((n_gdn, batch, 3, conv_dim), 1.0, np.float32),
        "rec_state": normal((n_gdn, batch, nv, dk, dv), STATE_STD, np.float32),
        "attn_norm": norm_weight((layers, hidden)),
        "ffn_norm": norm_weight((layers, hidden)),
        "final_norm": norm_weight((hidden,)),
        "q_norm": norm_weight((n_attn, head_dim)),
        "k_norm": norm_weight((n_attn, head_dim)),
        "wq": weight(n_attn, hidden, 2 * q_heads * head_dim),  # per head: [query | output gate]
        "wk": weight(n_attn, hidden, kv_heads * head_dim),
        "wv": weight(n_attn, hidden, kv_heads * head_dim),
        "wo": weight(n_attn, q_heads * head_dim, hidden),
        "w_qkv": weight(n_gdn, hidden, conv_dim),
        "w_z": weight(n_gdn, hidden, nv * dv),
        "w_b": weight(n_gdn, hidden, nv),
        "w_a": weight(n_gdn, hidden, nv),
        "conv_w": normal((n_gdn, conv_dim, 4), 0.5),
        "a_log": np.log(rng.uniform(0.5, 1.5, size=(n_gdn, nv))).astype(np.float32),
        "dt_bias": normal((n_gdn, nv), 0.25, np.float32),
        "o_norm": norm_weight((n_gdn, dv)),
        "w_out": weight(n_gdn, nv * dv, hidden),
        "w_gate": weight(layers, hidden, intermediate),
        "w_up": weight(layers, hidden, intermediate),
        "w_down": weight(layers, intermediate, hidden),
    }

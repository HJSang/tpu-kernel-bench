"""Independent float64 oracle for fused ragged convolution and GDN decode."""

import numpy as np


def run(qkv, b, a, conv_state, recurrent_state, conv_weight, conv_bias,
        a_log, dt_bias, query_start_loc, state_indices, distribution, seq_lens):
    qkv = np.asarray(qkv, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a = np.asarray(a, dtype=np.float64)
    original_conv = np.asarray(conv_state, dtype=np.float64)
    original_recurrent = np.asarray(recurrent_state, dtype=np.float64)
    conv_weight = np.asarray(conv_weight, dtype=np.float64)
    conv_bias = np.asarray(conv_bias, dtype=np.float64)
    a_log = np.asarray(a_log, dtype=np.float64)
    dt_bias = np.asarray(dt_bias, dtype=np.float64)
    query_start_loc = np.asarray(query_start_loc, dtype=np.int64)
    state_indices = np.asarray(state_indices, dtype=np.int64)
    seq_lens = np.asarray(seq_lens, dtype=np.int64)

    num_tokens, qkv_dim = qkv.shape
    num_v_heads, d_k, d_v = original_recurrent.shape[1:]
    packed_qk_dim = qkv_dim - num_v_heads * d_v
    if packed_qk_dim <= 0 or packed_qk_dim % (2 * d_k):
        raise ValueError("packed QKV and recurrent-state shapes are inconsistent")
    n_kq = packed_qk_dim // (2 * d_k)
    key_dim = n_kq * d_k
    if num_v_heads % n_kq:
        raise ValueError("GDN requires an integer value/query head ratio")
    kernel_size = conv_weight.shape[-1]
    if kernel_size != 4 or original_conv.shape[1] != kernel_size - 1:
        raise ValueError("this task uses width-4 convolution and three history rows")

    new_conv_state = original_conv.copy()
    new_recurrent_state = original_recurrent.copy()
    output = np.zeros((num_tokens, num_v_heads * d_v), dtype=np.float64)
    repeat_factor = num_v_heads // n_kq

    for req in range(int(distribution[2])):
        start = int(query_start_loc[req])
        end = int(query_start_loc[req + 1])
        query_len = end - start
        if query_len <= 0:
            continue
        slot = int(state_indices[req])
        has_initial_state = int(seq_lens[req]) - query_len > 0
        if has_initial_state:
            initial_conv = original_conv[slot]
            state = original_recurrent[slot].copy()
        else:
            initial_conv = np.zeros_like(original_conv[slot])
            state = np.zeros_like(original_recurrent[slot])

        # The history and the state writeback contain raw packed QKV, not SiLU
        # activations. Windows never cross a request boundary.
        x_full = np.concatenate([initial_conv, qkv[start:end]], axis=0)
        conv = np.broadcast_to(conv_bias, (query_len, qkv_dim)).copy()
        for tap in range(kernel_size):
            conv += (x_full[tap:tap + query_len]
                     * conv_weight[:, 0, tap][None, :])
        activated = conv / (1.0 + np.exp(-conv))
        new_conv_state[slot] = x_full[-(kernel_size - 1):]

        query = activated[:, :key_dim].reshape(query_len, n_kq, d_k)
        key = activated[:, key_dim:2 * key_dim].reshape(query_len, n_kq, d_k)
        value = activated[:, 2 * key_dim:].reshape(query_len, num_v_heads, d_v)
        query = np.repeat(query, repeat_factor, axis=1)
        key = np.repeat(key, repeat_factor, axis=1)
        query /= np.sqrt(np.sum(query * query, axis=-1, keepdims=True) + 1e-6)
        key /= np.sqrt(np.sum(key * key, axis=-1, keepdims=True) + 1e-6)
        query *= d_k ** -0.5

        beta = 1.0 / (1.0 + np.exp(-b[start:end]))
        softplus = np.logaddexp(0.0, a[start:end] + dt_bias[None, :])
        log_decay = -np.exp(a_log)[None, :] * softplus

        for t in range(query_len):
            decay = np.exp(log_decay[t])
            k_state = np.einsum("hd,hdm->hm", key[t], state, optimize=True)
            v_new = beta[t, :, None] * (value[t] - decay[:, None] * k_state)
            q_state = np.einsum("hd,hdm->hm", query[t], state, optimize=True)
            qk = np.sum(query[t] * key[t], axis=-1)[:, None]
            output[start + t] = (decay[:, None] * q_state + qk * v_new).reshape(-1)
            state = (state * decay[:, None, None]
                     + key[t, :, :, None] * v_new[:, None, :])
        new_recurrent_state[slot] = state

    return output, new_conv_state, new_recurrent_state

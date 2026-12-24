"""Plain-XLA ragged convolution and recurrent GDN with functional state writes."""

import jax
from jax import lax
import jax.numpy as jnp


def run(qkv, b, a, conv_state, recurrent_state, conv_weight, conv_bias,
        a_log, dt_bias, query_start_loc, state_indices, distribution, seq_lens):
    num_tokens, qkv_dim = qkv.shape
    num_reqs = state_indices.shape[0]
    num_v_heads, d_k, d_v = recurrent_state.shape[1:]
    n_kq = (qkv_dim - num_v_heads * d_v) // (2 * d_k)
    key_dim = n_kq * d_k
    repeat_factor = num_v_heads // n_kq
    kernel_size = conv_weight.shape[-1]

    token_ids = jnp.arange(num_tokens, dtype=jnp.int32)
    req_ids_by_token = jnp.arange(num_reqs + 1, dtype=jnp.int32)
    num_valid = distribution[2]
    valid_req = jnp.arange(num_reqs, dtype=jnp.int32) < num_valid
    last_valid_token = query_start_loc[num_valid]
    effective_starts = jnp.where(
        req_ids_by_token <= num_valid, query_start_loc, last_valid_token
    )
    req_ids = jnp.sum(
        token_ids[:, None] >= effective_starts[None, :], axis=1
    ) - 1
    req_ids = jnp.clip(req_ids, 0, num_reqs - 1)
    valid_token = token_ids < last_valid_token
    token_pos = token_ids - query_start_loc[req_ids]

    query_lens = query_start_loc[1:] - query_start_loc[:-1]
    has_initial = (seq_lens - query_lens) > 0
    fresh_valid = valid_req & ~has_initial

    gathered_conv = conv_state[state_indices]
    initial_conv = jnp.where(
        fresh_valid[:, None, None], jnp.zeros_like(gathered_conv), gathered_conv
    )
    working_conv = conv_state.at[state_indices].set(initial_conv)
    gathered_recurrent = recurrent_state[state_indices]
    initial_recurrent = jnp.where(
        fresh_valid[:, None, None, None],
        jnp.zeros_like(gathered_recurrent),
        gathered_recurrent,
    )
    working_recurrent = recurrent_state.at[state_indices].set(initial_recurrent)

    # Gather the raw-QKV window independently for every request. At token t,
    # tap k reads x_full[t+k], where x_full has three history rows.
    history = working_conv[state_indices[req_ids]]
    conv = jnp.broadcast_to(
        conv_bias.astype(jnp.float32), (num_tokens, qkv_dim)
    )
    token_rows = jnp.arange(num_tokens)
    for tap in range(kernel_size):
        offset = kernel_size - 1 - tap
        from_history = token_pos < offset
        history_index = jnp.clip(tap + token_pos, 0, kernel_size - 2)
        old_value = history[token_rows, history_index]
        source_token = jnp.clip(token_ids - offset, 0, num_tokens - 1)
        x_tap = jnp.where(
            from_history[:, None], old_value, qkv[source_token]
        )
        conv = conv + (
            x_tap.astype(jnp.float32)
            * conv_weight[:, 0, tap].astype(jnp.float32)[None, :]
        )
    activated = jax.nn.silu(conv)
    activated = jnp.where(valid_token[:, None], activated, 0.0)

    query = activated[:, :key_dim].reshape(num_tokens, n_kq, d_k)
    key = activated[:, key_dim:2 * key_dim].reshape(num_tokens, n_kq, d_k)
    value = activated[:, 2 * key_dim:].reshape(num_tokens, num_v_heads, d_v)
    query = jnp.repeat(query, repeat_factor, axis=1)
    key = jnp.repeat(key, repeat_factor, axis=1)
    query = query / jnp.sqrt(
        jnp.sum(query * query, axis=-1, keepdims=True) + 1e-6
    )
    key = key / jnp.sqrt(
        jnp.sum(key * key, axis=-1, keepdims=True) + 1e-6
    )
    query = query * (d_k ** -0.5)

    beta = jax.nn.sigmoid(b.astype(jnp.float32))
    softplus = jax.nn.softplus(a.astype(jnp.float32) + dt_bias.astype(jnp.float32))
    decay = jnp.exp(-jnp.exp(a_log.astype(jnp.float32))[None, :] * softplus)

    def token_step(states, operands):
        conv_states, recurrent_states = states
        q_now, k_now, v_now, beta_now, decay_now, x_now, req, valid = operands
        slot = state_indices[req]

        old_conv = conv_states[slot]
        next_conv = jnp.concatenate(
            [old_conv[1:], x_now[None, :].astype(old_conv.dtype)], axis=0
        )
        conv_states = conv_states.at[slot].set(
            jnp.where(valid, next_conv, old_conv)
        )

        state = recurrent_states[slot].astype(jnp.float32)
        decayed = state * decay_now[:, None, None]
        k_state = jnp.einsum(
            "hd,hdm->hm", k_now, state, precision=lax.Precision.HIGHEST
        )
        v_new = beta_now[:, None] * (v_now - decay_now[:, None] * k_state)
        q_state = jnp.einsum(
            "hd,hdm->hm", q_now, state, precision=lax.Precision.HIGHEST
        )
        qk = jnp.sum(q_now * k_now, axis=-1)[:, None]
        out = decay_now[:, None] * q_state + qk * v_new
        next_state = decayed + k_now[:, :, None] * v_new[:, None, :]
        recurrent_states = recurrent_states.at[slot].set(
            jnp.where(valid, next_state, state)
        )
        out = jnp.where(valid, out, 0.0)
        return (conv_states, recurrent_states), out.reshape(-1)

    (new_conv_state, new_recurrent_state), output = lax.scan(
        token_step,
        (working_conv, working_recurrent),
        (query, key, value, beta, decay, qkv, req_ids, valid_token),
    )
    return (
        output.astype(qkv.dtype),
        new_conv_state.astype(conv_state.dtype),
        new_recurrent_state.astype(recurrent_state.dtype),
    )

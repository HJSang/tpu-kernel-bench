"""Materialized-XLA token-recurrence KDA forward and automatic VJP."""
import jax
import jax.numpy as jnp

_LOWER_BOUND = -5.0


def _forward(query, key, value, gate, beta, initial_state, a_log, delta_time_bias, segment_ids):
    heads, batch, time, key_dim = query.shape
    value_dim = value.shape[-1]
    q = query.astype(jnp.float32)
    k = key.astype(jnp.float32)
    q_rstd = jax.lax.rsqrt(jnp.sum(q * q, axis=-1, keepdims=True) + 1e-6)
    k_rstd = jax.lax.rsqrt(jnp.sum(k * k, axis=-1, keepdims=True) + 1e-6)
    q = q * q_rstd * (key_dim ** -0.5)
    k = k * k_rstd

    raw_gate = gate.astype(jnp.float32) + delta_time_bias.reshape(heads, 1, 1, key_dim)
    gate_z = jnp.exp(a_log.astype(jnp.float32)).reshape(heads, 1, 1, 1) * raw_gate
    decay = jnp.exp(_LOWER_BOUND * jax.nn.sigmoid(gate_z))

    # Scan time, retaining a static [B, N, H, K, V] recurrent state. Advanced
    # indexing selects one independent state per (batch, head) token lane.
    q_t = jnp.transpose(q, (2, 1, 0, 3))
    k_t = jnp.transpose(k, (2, 1, 0, 3))
    v_t = jnp.transpose(value.astype(jnp.float32), (2, 1, 0, 3))
    decay_t = jnp.transpose(decay, (2, 1, 0, 3))
    beta_t = jnp.transpose(beta.astype(jnp.float32), (2, 1, 0))
    segments_t = jnp.transpose(segment_ids)
    batch_index = jnp.arange(batch)[:, None]
    head_index = jnp.arange(heads)[None, :]

    def step(states, operands):
        q_now, k_now, v_now, decay_now, beta_now, segment_now = operands
        # segment_now is [B]; a trailing axis makes both [B, 1] so they broadcast against head_index [1, H]
        state_index = jnp.clip(segment_now.astype(jnp.int32) - 1, 0, states.shape[1] - 1)[:, None]
        valid = ((segment_now > 0) & (segment_now <= states.shape[1]))[:, None]
        previous = states[batch_index, state_index, head_index]
        decayed = previous * decay_now[..., None]
        prediction = jnp.einsum("bhk,bhkv->bhv", k_now, decayed)
        residual = v_now - prediction
        new_state = decayed + (beta_now[..., None] * k_now)[..., None] * residual[..., None, :]
        states = states.at[batch_index, state_index, head_index].set(
            jnp.where(valid[:, :, None, None], new_state, previous)
        )
        out = jnp.einsum("bhk,bhkv->bhv", q_now, new_state)
        out = jnp.where(valid[..., None], out, 0.0)
        return states, out

    final_state, output = jax.lax.scan(step, initial_state.astype(jnp.float32),
        (q_t, k_t, v_t, decay_t, beta_t, segments_t))
    output = jnp.transpose(output, (2, 1, 0, 3)).astype(query.dtype)
    return output, final_state


def run(query, key, value, gate, beta, initial_state, a_log, delta_time_bias,
        segment_ids, dout, dfinal_state):
    def objective(q, k, v, g, b, state, a, bias):
        out, final = _forward(q, k, v, g, b, state, a, bias, segment_ids)
        loss = jnp.sum(out.astype(jnp.float32) * dout.astype(jnp.float32))
        loss += jnp.sum(final * dfinal_state)
        return loss, (out, final)

    (_, (out, final)), grads = jax.value_and_grad(objective, argnums=tuple(range(8)), has_aux=True)(
        query, key, value, gate, beta, initial_state, a_log, delta_time_bias
    )
    token_mask = segment_ids > 0
    grads = (
        *(g * token_mask[None, :, :, None] for g in grads[:4]),
        grads[4] * token_mask[None, :, :],
        *grads[5:],
    )
    return (out, final, *grads)

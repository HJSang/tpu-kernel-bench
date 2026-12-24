"""Independent float64 KDA forward and analytic reverse-mode reference.

The implementation deliberately uses explicit token loops and analytic reverse
recurrences rather than Tokamax or automatic differentiation. It stores per-token
states, so the public smoke shapes are intentionally small; production-scale
admission needs a memory-efficient independent control as well.
"""
import numpy as np

_LOWER_BOUND = -5.0


def _l2_backward(x, rstd, grad):
    x = np.asarray(x, dtype=np.float64)
    grad = np.asarray(grad, dtype=np.float64)
    return (
        rstd * grad
        - x * (rstd**3) * np.sum(grad * x, axis=-1, keepdims=True)
    )


def run(query, key, value, gate, beta, initial_state, a_log, delta_time_bias,
        segment_ids, dout, dfinal_state):
    q_input = np.asarray(query, dtype=np.float64)
    k_input = np.asarray(key, dtype=np.float64)
    v = np.asarray(value, dtype=np.float64)
    raw_gate = np.asarray(gate, dtype=np.float64)
    beta = np.asarray(beta, dtype=np.float64)
    states = np.asarray(initial_state, dtype=np.float64).copy()
    a_log = np.asarray(a_log, dtype=np.float64)
    bias = np.asarray(delta_time_bias, dtype=np.float64)
    segment_ids = np.asarray(segment_ids, dtype=np.int32)
    dout = np.asarray(dout, dtype=np.float64)
    dfinal_state = np.asarray(dfinal_state, dtype=np.float64)

    heads, batch, time, key_dim = q_input.shape
    value_dim = v.shape[-1]
    segments = states.shape[1]
    if k_input.shape != q_input.shape:
        raise ValueError("query and key shapes differ")
    if raw_gate.shape != q_input.shape or beta.shape != (heads, batch, time):
        raise ValueError("gate or beta shape differs from the KDA contract")
    if segment_ids.shape != (batch, time):
        raise ValueError("segment_ids must have shape [batch, time]")
    if bias.shape != (heads * key_dim,):
        raise ValueError("delta_time_bias must have shape [heads * key_dim]")

    q_rstd = 1.0 / np.sqrt(np.sum(q_input * q_input, axis=-1, keepdims=True) + 1e-6)
    k_rstd = 1.0 / np.sqrt(np.sum(k_input * k_input, axis=-1, keepdims=True) + 1e-6)
    q_norm = q_input * q_rstd
    k_norm = k_input * k_rstd
    q_scaled = q_norm * (key_dim ** -0.5)

    gate_input = raw_gate + bias.reshape(heads, 1, 1, key_dim)
    gate_z = np.exp(a_log).reshape(heads, 1, 1, 1) * gate_input
    gate_sigmoid = 1.0 / (1.0 + np.exp(-gate_z))
    log_decay = _LOWER_BOUND * gate_sigmoid
    decay = np.exp(log_decay)

    output = np.zeros((heads, batch, time, value_dim), dtype=np.float64)
    previous_states = np.zeros(
        (heads, batch, time, key_dim, value_dim), dtype=np.float64
    )
    decayed_states = np.zeros_like(previous_states)
    residuals = np.zeros((heads, batch, time, value_dim), dtype=np.float64)

    for h in range(heads):
        for b in range(batch):
            for t in range(time):
                segment = int(segment_ids[b, t])
                if segment < 0 or segment > segments:
                    raise ValueError("segment IDs must be zero or in [1, segments]")
                if segment == 0:
                    continue
                state_index = segment - 1
                previous = states[b, state_index, h].copy()
                decayed = previous * decay[h, b, t, :, None]
                prediction = k_norm[h, b, t] @ decayed
                residual = v[h, b, t] - prediction
                new_state = decayed + (
                    beta[h, b, t] * k_norm[h, b, t]
                )[:, None] * residual[None, :]
                output[h, b, t] = q_scaled[h, b, t] @ new_state
                states[b, state_index, h] = new_state
                previous_states[h, b, t] = previous
                decayed_states[h, b, t] = decayed
                residuals[h, b, t] = residual
    final_state = states

    dq_scaled = np.zeros_like(q_input)
    dk_norm = np.zeros_like(k_input)
    dv = np.zeros_like(v)
    dg = np.zeros_like(raw_gate)
    dbeta = np.zeros_like(beta)
    da_log = np.zeros_like(a_log)
    dbias = np.zeros_like(bias)
    dstates = dfinal_state.copy()

    for h in range(heads):
        for b in range(batch):
            for t in range(time - 1, -1, -1):
                segment = int(segment_ids[b, t])
                if segment == 0:
                    continue
                state_index = segment - 1
                previous = previous_states[h, b, t]
                decayed = decayed_states[h, b, t]
                residual = residuals[h, b, t]
                k_now = k_norm[h, b, t]
                beta_now = beta[h, b, t]

                dnew = dstates[b, state_index, h] + np.outer(
                    q_scaled[h, b, t], dout[h, b, t]
                )
                # Reconstruct the small token state rather than retaining a
                # second full H/B/T/K/V tensor solely for the query gradient.
                new_state = decayed + (beta_now * k_now)[:, None] * residual[None, :]
                dq_scaled[h, b, t] = dout[h, b, t] @ new_state.T

                dresidual = beta_now * np.sum(k_now[:, None] * dnew, axis=0)
                dbeta[h, b, t] = np.sum(
                    (k_now[:, None] * residual[None, :]) * dnew
                )
                dk_from_update = beta_now * np.sum(
                    residual[None, :] * dnew, axis=1
                )
                dk_from_prediction = -np.sum(
                    decayed * dresidual[None, :], axis=1
                )
                dk_norm[h, b, t] = dk_from_update + dk_from_prediction
                dv[h, b, t] = dresidual

                ddecayed = dnew - np.outer(k_now, dresidual)
                dstates[b, state_index, h] = decay[h, b, t, :, None] * ddecayed
                dlog_decay = np.sum(
                    previous * ddecayed * decay[h, b, t, :, None], axis=1
                )
                dsigmoid = _LOWER_BOUND * dlog_decay
                dz = dsigmoid * gate_sigmoid[h, b, t] * (1.0 - gate_sigmoid[h, b, t])
                du = np.exp(a_log[h]) * dz
                dg[h, b, t] = du
                da_log[h] += np.sum(dz * gate_z[h, b, t])
                dbias.reshape(heads, key_dim)[h] += du

    dq = _l2_backward(q_input, q_rstd, dq_scaled * (key_dim ** -0.5))
    dk = _l2_backward(k_input, k_rstd, dk_norm)
    return (
        output,
        final_state,
        dq,
        dk,
        dv,
        dg,
        dbeta,
        dstates,
        da_log,
        dbias,
    )

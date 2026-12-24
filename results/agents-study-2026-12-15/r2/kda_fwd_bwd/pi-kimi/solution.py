import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _kernel(q_ref, k_ref, v_ref, g_ref, beta_ref, initial_ref, a_ref,
            bias_ref, segment_ref, dout_ref, dfinal_ref, out_ref,
            final_ref, dq_ref, dk_ref, dv_ref, dg_ref, dbeta_ref,
            dinitial_ref, da_part_ref, dbias_part_ref, prev_scratch,
            residual_scratch, new_scratch, q_scratch, k_scratch,
            decay_scratch, sigmoid_scratch):
    b = pl.program_id(0)
    h = pl.program_id(1)
    time = q_ref.shape[2]
    segments = initial_ref.shape[1]
    key_dim = q_ref.shape[-1]
    scale = key_dim ** -0.5
    states = initial_ref[0, :, 0].astype(jnp.float32)
    dstates = dfinal_ref[0, :, 0].astype(jnp.float32)
    da = jnp.zeros((), jnp.float32)
    dbias = jnp.zeros((key_dim,), jnp.float32)
    exp_a = jnp.exp(a_ref[0, h])
    bias_matrix = bias_ref[0].reshape(a_ref.shape[1], key_dim)
    bias = jnp.sum(jnp.where(
        (jnp.arange(a_ref.shape[1]) == h)[:, None], bias_matrix, 0.0), axis=0)

    def forward(t, carry):
        states, = carry
        segment = segment_ref[0, 0, t]
        index = jnp.maximum(segment - 1, 0)
        valid = segment > 0
        q_raw = q_ref[0, 0, t].astype(jnp.float32)
        k_raw = k_ref[0, 0, t].astype(jnp.float32)
        q_rstd = jax.lax.rsqrt(jnp.sum(q_raw * q_raw) + 1e-6)
        k_rstd = jax.lax.rsqrt(jnp.sum(k_raw * k_raw) + 1e-6)
        q_now = q_raw * q_rstd * scale
        k_now = k_raw * k_rstd
        z = exp_a * (g_ref[0, 0, t].astype(jnp.float32) + bias)
        sigmoid = jax.nn.sigmoid(z)
        decay = jnp.exp(-5.0 * sigmoid)
        selected = (jnp.arange(segments) == index)[:, None, None]
        previous = jnp.sum(jnp.where(selected, states, 0.0), axis=0)
        decayed = previous * decay[:, None]
        value = v_ref[0, 0, t].astype(jnp.float32)
        residual = value - jnp.sum(k_now[:, None] * decayed, axis=0)
        beta = beta_ref[0, 0, t, 0].astype(jnp.float32)
        new_state = decayed + (beta * k_now)[:, None] * residual[None, :]
        states = jnp.where(selected & valid, new_state[None, :, :], states)
        output = jnp.sum(q_now[:, None] * new_state, axis=0)
        out_ref[0, 0, t] = jnp.where(valid, output, 0.0).astype(jnp.bfloat16)
        prev_scratch[t] = previous
        residual_scratch[t, 0] = residual
        new_scratch[t] = new_state
        q_scratch[t] = q_now
        k_scratch[t] = k_now
        decay_scratch[t] = decay
        sigmoid_scratch[t] = sigmoid
        return (states,)

    (states,) = jax.lax.fori_loop(0, time, forward, (states,))
    final_ref[0, :, 0] = states

    def backward(reverse_t, carry):
        dstates, da, dbias = carry
        t = time - 1 - reverse_t
        segment = segment_ref[0, 0, t]
        index = jnp.maximum(segment - 1, 0)
        valid = segment > 0
        q_now = q_scratch[t]
        k_now = k_scratch[t]
        decay = decay_scratch[t]
        sigmoid = sigmoid_scratch[t]
        previous = prev_scratch[t]
        dout = dout_ref[0, 0, t].astype(jnp.float32)
        beta = beta_ref[0, 0, t, 0].astype(jnp.float32)
        decayed = previous * decay[:, None]
        residual = residual_scratch[t, 0]
        new_state = new_scratch[t]
        selected = (jnp.arange(segments) == index)[:, None, None]
        dstate = jnp.sum(jnp.where(selected, dstates, 0.0), axis=0)
        dnew = dstate + q_now[:, None] * dout[None, :]
        dq_now = jnp.sum(new_state * dout[None, :], axis=1)
        dresidual = beta * jnp.sum(k_now[:, None] * dnew, axis=0)
        dbeta = jnp.sum(k_now[:, None] * residual[None, :] * dnew)
        dk_now = (beta * jnp.sum(residual[None, :] * dnew, axis=1)
                  - jnp.sum(decayed * dresidual[None, :], axis=1))
        ddecayed = dnew - k_now[:, None] * dresidual[None, :]
        next_dstate = decay[:, None] * ddecayed
        dstates = jnp.where(selected & valid, next_dstate[None, :, :], dstates)
        dlog_decay = jnp.sum(previous * ddecayed * decay[:, None], axis=1)
        dz = -5.0 * dlog_decay * sigmoid * (1.0 - sigmoid)
        z = exp_a * (g_ref[0, 0, t].astype(jnp.float32) + bias)
        du = exp_a * dz
        q_raw = q_ref[0, 0, t].astype(jnp.float32)
        k_raw = k_ref[0, 0, t].astype(jnp.float32)
        q_rstd = jax.lax.rsqrt(jnp.sum(q_raw * q_raw) + 1e-6)
        k_rstd = jax.lax.rsqrt(jnp.sum(k_raw * k_raw) + 1e-6)
        dq_scaled = dq_now * scale
        dq = q_rstd * dq_scaled - q_raw * q_rstd ** 3 * jnp.sum(dq_scaled * q_raw)
        dk = k_rstd * dk_now - k_raw * k_rstd ** 3 * jnp.sum(dk_now * k_raw)
        dq_ref[0, 0, t] = jnp.where(valid, dq, 0.0).astype(jnp.bfloat16)
        dk_ref[0, 0, t] = jnp.where(valid, dk, 0.0).astype(jnp.bfloat16)
        dv_ref[0, 0, t] = jnp.where(valid, dresidual, 0.0).astype(jnp.bfloat16)
        dg_ref[0, 0, t] = jnp.where(valid, du, 0.0).astype(jnp.bfloat16)
        dbeta_ref[0, 0, t, 0:1] = jnp.where(
            valid, dbeta, 0.0).astype(jnp.bfloat16)[None]
        da += jnp.where(valid, jnp.sum(dz * z), 0.0)
        dbias += jnp.where(valid, du, 0.0)
        return dstates, da, dbias

    dstates, da, dbias = jax.lax.fori_loop(
        0, time, backward, (dstates, da, dbias))
    dinitial_ref[0, :, 0] = dstates
    da_part_ref[0, 0, 0, 0:1] = da[None]
    dbias_part_ref[0, 0, 0, :] = dbias


def _pallas_call(grid, in_specs, out_specs, out_shapes, scratch_shapes, *args):
    return pl.pallas_call(
        _kernel,
        grid=grid,
        in_specs=in_specs,
        out_specs=out_specs,
        out_shape=out_shapes,
        scratch_shapes=scratch_shapes,
        compiler_params=pltpu.CompilerParams(disable_bounds_checks=True),
        interpret=None if jax.default_backend() == "tpu" else pltpu.InterpretParams(),
    )(*args)


def run(query, key, value, gate, beta, initial_state, a_log, delta_time_bias,
        segment_ids, dout, dfinal_state):
    heads, batch, time, key_dim = query.shape
    value_dim = value.shape[-1]
    segments = initial_state.shape[1]
    grid = (batch, heads)
    q_spec = pl.BlockSpec((1, 1, time, key_dim), lambda b, h: (h, b, 0, 0))
    v_spec = pl.BlockSpec((1, 1, time, value_dim), lambda b, h: (h, b, 0, 0))
    beta_spec = pl.BlockSpec((1, 1, time, 1), lambda b, h: (h, b, 0, 0))
    state_spec = pl.BlockSpec((1, segments, 1, key_dim, value_dim),
                              lambda b, h: (b, 0, h, 0, 0))
    segment_spec = pl.BlockSpec((1, 1, time), lambda b, h: (b, 0, 0))
    scalar_spec = pl.BlockSpec((1, 1, 1, 1), lambda b, h: (b, h, 0, 0))
    bias_part_spec = pl.BlockSpec((1, 1, 1, key_dim), lambda b, h: (b, h, 0, 0))
    token_shape = jax.ShapeDtypeStruct((heads, batch, time, value_dim), jnp.bfloat16)
    qgrad_shape = jax.ShapeDtypeStruct((heads, batch, time, key_dim), jnp.bfloat16)
    beta_grad_shape = jax.ShapeDtypeStruct((heads, batch, time, 1), jnp.bfloat16)
    state_shape = jax.ShapeDtypeStruct(initial_state.shape, jnp.float32)
    outputs = _pallas_call(
        grid,
        [q_spec, q_spec, v_spec, q_spec, beta_spec, state_spec,
         pl.BlockSpec((1, heads), lambda b, h: (0, 0)),
         pl.BlockSpec((1, heads * key_dim), lambda b, h: (0, 0)),
         segment_spec, v_spec, state_spec],
        [v_spec, state_spec, q_spec, q_spec, v_spec, q_spec, beta_spec,
         state_spec, scalar_spec, bias_part_spec],
        [token_shape, state_shape, qgrad_shape, qgrad_shape, token_shape,
         qgrad_shape, beta_grad_shape, state_shape,
         jax.ShapeDtypeStruct((batch, heads, 1, 1), jnp.float32),
         jax.ShapeDtypeStruct((batch, heads, 1, key_dim), jnp.float32)],
        [pltpu.VMEM((time, key_dim, value_dim), jnp.float32),
         pltpu.VMEM((time, 1, value_dim), jnp.float32),
         pltpu.VMEM((time, key_dim, value_dim), jnp.float32),
         pltpu.VMEM((time, key_dim), jnp.float32),
         pltpu.VMEM((time, key_dim), jnp.float32),
         pltpu.VMEM((time, key_dim), jnp.float32),
         pltpu.VMEM((time, key_dim), jnp.float32)],
        query, key, value, gate, beta[..., None], initial_state,
        a_log[None, :], delta_time_bias[None, :], segment_ids[:, None, :],
        dout, dfinal_state)
    return (*outputs[:6], outputs[6][..., 0], outputs[7],
            jnp.sum(outputs[8], axis=0).reshape(heads),
            jnp.sum(outputs[9], axis=0).reshape(-1))

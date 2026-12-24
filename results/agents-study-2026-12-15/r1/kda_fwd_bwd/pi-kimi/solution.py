import functools
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _mm(a, b):
    return jax.lax.dot(a.astype(jnp.bfloat16), b.astype(jnp.bfloat16),
                       precision=jax.lax.Precision.DEFAULT,
                       preferred_element_type=jnp.float32)


def _fwd_body(q_ref, k_ref, v_ref, g_ref, beta_ref, h0_ref, seg_ref,
              a_ref, bias_ref, out_ref, final_ref, history_ref,
              batch, time):
    pid = pl.program_id(0)
    b = pid % batch
    h = pid // batch
    q = q_ref[0].astype(jnp.float32)
    k = k_ref[0].astype(jnp.float32)
    gate = g_ref[0].astype(jnp.float32)
    value = v_ref[0].astype(jnp.float32)
    beta = beta_ref[0, :, 0].astype(jnp.float32)
    initial = h0_ref[0]
    q = q * jax.lax.rsqrt(jnp.sum(q * q, axis=-1, keepdims=True) + 1e-6)
    k = k * jax.lax.rsqrt(jnp.sum(k * k, axis=-1, keepdims=True) + 1e-6)
    q = q * (q.shape[-1] ** -0.5)
    ea = jnp.exp(a_ref[h])
    z = ea * (gate + bias_ref[h])
    sigmoid = jax.nn.sigmoid(z)
    decay = jnp.exp(-5.0 * sigmoid)
    final = initial
    slots = jnp.arange(initial.shape[0])

    def step(t, carry):
        state, old_segment, final = carry
        segment = seg_ref[0, 0, t]
        valid = segment > 0
        new_index = jnp.clip(segment - 1, 0, initial.shape[0] - 1)
        old_index = jnp.clip(old_segment - 1, 0, initial.shape[0] - 1)
        changed = segment != old_segment
        old_mask = (slots == old_index)[:, None, None]
        new_mask = (slots == new_index)[:, None, None]
        old_value = jnp.sum(jnp.where(old_mask, final, 0.0), axis=0)
        final_update = jnp.where(changed & (old_segment > 0), state, old_value)
        final_now = jnp.where(old_mask, final_update[None, :, :], final)
        selected = jnp.sum(jnp.where(new_mask, initial, 0.0), axis=0)
        state = jnp.where(changed, selected, state)
        state = jnp.where(valid, state, jnp.zeros_like(state))
        previous = state
        history_ref[0, t] = previous
        d = decay[t]
        kn = k[t]
        vv = value[t]
        bb = beta[t]
        decayed = previous * d[:, None]
        prediction = _mm(kn[None, :], decayed)[0]
        residual = vv - prediction
        new_state = decayed + (bb * kn)[:, None] * residual[None, :]
        state = jnp.where(valid, new_state, previous)
        result = _mm(q[t][None, :], state)[0]
        result = jnp.where(valid, result, 0.0)
        out_ref[0, t] = result.astype(out_ref.dtype)
        return state, segment, final_now

    state = jnp.zeros_like(initial[0])
    last_segment = jnp.int32(0)
    for t in range(time):
        state, last_segment, final = step(t, (state, last_segment, final))
    last_index = jnp.clip(last_segment - 1, 0, initial.shape[0] - 1)
    last_mask = (slots == last_index)[:, None, None]
    last_value = jnp.sum(jnp.where(last_mask, final, 0.0), axis=0)
    final_update = jnp.where(last_segment > 0, state, last_value)
    final = jnp.where(last_mask, final_update[None, :, :], final)
    final_ref[0] = final


def _bwd_body(q_ref, k_ref, v_ref, g_ref, beta_ref, history_ref, seg_ref,
              a_ref, bias_ref, dout_ref, dfinal_ref,
              dq_ref, dk_ref, dv_ref, dg_ref, dbeta_ref, dinitial_ref,
              da_ref, dbias_ref, batch, time):
    pid = pl.program_id(0)
    b = pid % batch
    h = pid // batch
    q = q_ref[0].astype(jnp.float32)
    k = k_ref[0].astype(jnp.float32)
    gate = g_ref[0].astype(jnp.float32)
    value = v_ref[0].astype(jnp.float32)
    beta = beta_ref[0, :, 0].astype(jnp.float32)
    dout = dout_ref[0].astype(jnp.float32)
    q_rstd = jax.lax.rsqrt(jnp.sum(q * q, axis=-1, keepdims=True) + 1e-6)
    k_rstd = jax.lax.rsqrt(jnp.sum(k * k, axis=-1, keepdims=True) + 1e-6)
    scale = q.shape[-1] ** -0.5
    qn = q * q_rstd * scale
    kn = k * k_rstd
    ea = jnp.exp(a_ref[h])
    z = ea * (gate + bias_ref[h])
    sigmoid = jax.nn.sigmoid(z)
    decay = jnp.exp(-5.0 * sigmoid)
    dfinal = dfinal_ref[0]
    dinitial = dfinal
    slots = jnp.arange(dinitial.shape[0])

    def step(i, carry):
        dstate, old_segment, da, dbias, dinitial = carry
        t = time - 1 - i
        segment = seg_ref[0, 0, t]
        valid = segment > 0
        new_index = jnp.clip(segment - 1, 0, dinitial.shape[0] - 1)
        old_index = jnp.clip(old_segment - 1, 0, dinitial.shape[0] - 1)
        changed = segment != old_segment
        old_mask = (slots == old_index)[:, None, None]
        new_mask = (slots == new_index)[:, None, None]
        old_value = jnp.sum(jnp.where(old_mask, dinitial, 0.0), axis=0)
        di_update = jnp.where(changed & (old_segment > 0), dstate, old_value)
        di_now = jnp.where(old_mask, di_update[None, :, :], dinitial)
        selected = jnp.sum(jnp.where(new_mask, dfinal, 0.0), axis=0)
        dstate = jnp.where(changed, selected, dstate)
        dstate = jnp.where(valid, dstate, jnp.zeros_like(dstate))

        previous = history_ref[0, t]
        d = decay[t]
        kt = kn[t]
        vv = value[t]
        bb = beta[t]
        decayed = previous * d[:, None]
        residual = vv - _mm(kt[None, :], decayed)[0]
        new_state = decayed + (bb * kt)[:, None] * residual[None, :]
        dnew = dstate + qn[t][:, None] * dout[t][None, :]
        dq_scaled = _mm(dout[t][None, :], new_state.T)[0]
        dresidual = bb * _mm(kt[None, :], dnew)[0]
        dbeta = jnp.sum((kt[:, None] * residual[None, :]) * dnew)
        dk_update = bb * _mm(dnew, residual[:, None])[:, 0]
        dk_prediction = -_mm(decayed, dresidual[:, None])[:, 0]
        dk_norm = dk_update + dk_prediction
        dv = dresidual
        ddecayed = dnew - kt[:, None] * dresidual[None, :]
        next_dstate = d[:, None] * ddecayed
        dlog_decay = jnp.sum(previous * ddecayed * d[:, None], axis=1)
        dz = (-5.0 * dlog_decay) * sigmoid[t] * (1.0 - sigmoid[t])
        du = ea * dz
        dgate = du
        da_now = da + jnp.sum(dz * z[t])
        dbias_now = dbias + du

        dqs = dq_scaled * scale
        dq = q_rstd[t] * dqs - q[t] * (q_rstd[t] ** 3) * jnp.sum(dqs * q[t])
        dk = k_rstd[t] * dk_norm - k[t] * (k_rstd[t] ** 3) * jnp.sum(dk_norm * k[t])
        dq_ref[0, t] = jnp.where(valid, dq, 0.0).astype(dq_ref.dtype)
        dk_ref[0, t] = jnp.where(valid, dk, 0.0).astype(dk_ref.dtype)
        dv_ref[0, t] = jnp.where(valid, dv, 0.0).astype(dv_ref.dtype)
        dg_ref[0, t] = jnp.where(valid, dgate, 0.0).astype(dg_ref.dtype)
        dbeta_ref[0, t, :] = jnp.reshape(
            jnp.where(valid, dbeta, 0.0).astype(dbeta_ref.dtype), (1,))
        zero = jnp.zeros_like(dstate)
        return (jnp.where(valid, next_dstate, zero), segment,
                jnp.where(valid, da_now, da), jnp.where(valid, dbias_now, dbias),
                di_now)

    dstate = jnp.zeros_like(dinitial[0])
    last_segment = jnp.int32(0)
    da = jnp.float32(0)
    dbias = jnp.zeros(q.shape[-1], jnp.float32)
    for i in range(time):
        dstate, last_segment, da, dbias, dinitial = step(
            i, (dstate, last_segment, da, dbias, dinitial))
    last_index = jnp.clip(last_segment - 1, 0, dinitial.shape[0] - 1)
    last_mask = (slots == last_index)[:, None, None]
    last_value = jnp.sum(jnp.where(last_mask, dinitial, 0.0), axis=0)
    di_update = jnp.where(last_segment > 0, dstate, last_value)
    dinitial = jnp.where(last_mask, di_update[None, :, :], dinitial)
    dinitial_ref[0] = dinitial
    da_ref[0, 0, :] = jnp.reshape(da, (1,))
    dbias_ref[0, 0, :] = dbias


def _call_kernels(q, k, v, g, beta, h0, seg, a, bias, dout, dfinal):
    heads, batch, time, key_dim = q.shape
    value_dim = v.shape[-1]
    segments = h0.shape[1]
    bh = batch * heads
    qb = q.reshape(bh, time, key_dim)
    kb = k.reshape(bh, time, key_dim)
    vb = v.reshape(bh, time, value_dim)
    gb = g.reshape(bh, time, key_dim)
    bb = beta.reshape(bh, time, 1)
    h0b = h0.transpose(2, 0, 1, 3, 4).reshape(bh, segments, key_dim, value_dim)
    dob = dout.reshape(bh, time, value_dim)
    dfb = dfinal.transpose(2, 0, 1, 3, 4).reshape(bh, segments, key_dim, value_dim)
    bias2 = bias.reshape(heads, key_dim)
    interpret = pltpu.InterpretParams() if jax.default_backend() != "tpu" else False
    tok_k = pl.BlockSpec((1, time, key_dim), lambda p: (p, 0, 0))
    tok_v = pl.BlockSpec((1, time, value_dim), lambda p: (p, 0, 0))
    tok_b = pl.BlockSpec((1, time, 1), lambda p: (p, 0, 0))
    state_s = pl.BlockSpec((1, segments, key_dim, value_dim), lambda p: (p, 0, 0, 0))
    seg_s = pl.BlockSpec((1, 1, time), lambda p: (p % batch, 0, 0))
    a_s = pl.BlockSpec((heads,), lambda p: (0,))
    bias_s = pl.BlockSpec((heads, key_dim), lambda p: (0, 0))
    hist_s = pl.BlockSpec((1, time, key_dim, value_dim), lambda p: (p, 0, 0, 0))
    common_in = [tok_k, tok_k, tok_v, tok_k, tok_b]
    fwd_out = [jax.ShapeDtypeStruct((bh, time, value_dim), q.dtype),
               jax.ShapeDtypeStruct((bh, segments, key_dim, value_dim), jnp.float32),
               jax.ShapeDtypeStruct((bh, time, key_dim, value_dim), jnp.float32)]
    fwd = pl.pallas_call(
        functools.partial(_fwd_body, batch=batch, time=time),
        grid=(bh,), in_specs=common_in + [state_s, seg_s, a_s, bias_s],
        out_specs=[tok_v, state_s, hist_s], out_shape=fwd_out,
        interpret=interpret,
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=64 * 1024 * 1024))
    seg3 = seg.reshape(batch, 1, time)
    out, final, history = fwd(qb, kb, vb, gb, bb, h0b, seg3, a, bias2)
    bwd_out = [jax.ShapeDtypeStruct((bh, time, key_dim), q.dtype),
               jax.ShapeDtypeStruct((bh, time, key_dim), q.dtype),
               jax.ShapeDtypeStruct((bh, time, value_dim), v.dtype),
               jax.ShapeDtypeStruct((bh, time, key_dim), g.dtype),
               jax.ShapeDtypeStruct((bh, time, 1), beta.dtype),
               jax.ShapeDtypeStruct((bh, segments, key_dim, value_dim), jnp.float32),
               jax.ShapeDtypeStruct((bh, 1, 1), jnp.float32),
               jax.ShapeDtypeStruct((bh, 1, key_dim), jnp.float32)]
    bwd = pl.pallas_call(
        functools.partial(_bwd_body, batch=batch, time=time),
        grid=(bh,),
        in_specs=common_in + [hist_s, seg_s, a_s, bias_s, tok_v, state_s],
        out_specs=[tok_k, tok_k, tok_v, tok_k, tok_b, state_s,
                   pl.BlockSpec((1, 1, 1), lambda p: (p, 0, 0)),
                   pl.BlockSpec((1, 1, key_dim), lambda p: (p, 0, 0))],
        out_shape=bwd_out, interpret=interpret,
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=64 * 1024 * 1024))
    grads = bwd(qb, kb, vb, gb, bb, history, seg3, a, bias2, dob, dfb)
    dq, dk, dv, dg, db, dh0, da_parts, dbias_parts = grads
    da = da_parts.reshape(heads, batch).sum(axis=1)
    dbias = dbias_parts.reshape(heads, batch, key_dim).sum(axis=1).reshape(-1)
    return (out.reshape(heads, batch, time, value_dim),
            final.reshape(heads, batch, segments, key_dim, value_dim).transpose(1, 2, 0, 3, 4),
            dq.reshape(q.shape), dk.reshape(k.shape), dv.reshape(v.shape),
            dg.reshape(g.shape), db.reshape(beta.shape),
            dh0.reshape(heads, batch, segments, key_dim, value_dim).transpose(1, 2, 0, 3, 4),
            da, dbias)


def run(query, key, value, gate, beta, initial_state, a_log, delta_time_bias,
        segment_ids, dout, dfinal_state):
    return _call_kernels(query, key, value, gate, beta, initial_state,
                         segment_ids, a_log, delta_time_bias, dout, dfinal_state)

"""KDA forward + full VJP: one Pallas token-recurrence kernel with a hand-written adjoint.

Layout: two heads of one batch row are packed side by side in the lane axis, so the recurrent
state of a pair is [K, 2V] (full 128-lane vregs for V=64).  V-vectors are natural rows; K-vectors
are needed as columns, so XLA hands them over time-on-lanes ([K, (head, t mod V)]) and the kernel
extracts/broadcasts a column with one dynamic gather per vreg, and writes K-vector results back
into the same layout with a lane select.  The forward loop stores the decayed state of every
token in VMEM scratch; the reverse loop runs the adjoint recurrence against it.
"""
import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_LOWER_BOUND = -5.0


# ----------------------------------------------------------------------------- fallback (XLA)
def _fallback_forward(query, key, value, gate, beta, initial_state, a_log, delta_time_bias, segment_ids):
    heads, batch, time, key_dim = query.shape
    q = query.astype(jnp.float32)
    k = key.astype(jnp.float32)
    q = q * lax.rsqrt(jnp.sum(q * q, axis=-1, keepdims=True) + 1e-6) * (key_dim ** -0.5)
    k = k * lax.rsqrt(jnp.sum(k * k, axis=-1, keepdims=True) + 1e-6)
    raw_gate = gate.astype(jnp.float32) + delta_time_bias.reshape(heads, 1, 1, key_dim)
    gate_z = jnp.exp(a_log.astype(jnp.float32)).reshape(heads, 1, 1, 1) * raw_gate
    decay = jnp.exp(_LOWER_BOUND * jax.nn.sigmoid(gate_z))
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
        state_index = jnp.clip(segment_now.astype(jnp.int32) - 1, 0, states.shape[1] - 1)[:, None]
        valid = ((segment_now > 0) & (segment_now <= states.shape[1]))[:, None]
        previous = states[batch_index, state_index, head_index]
        decayed = previous * decay_now[..., None]
        residual = v_now - jnp.einsum("bhk,bhkv->bhv", k_now, decayed)
        new_state = decayed + (beta_now[..., None] * k_now)[..., None] * residual[..., None, :]
        states = states.at[batch_index, state_index, head_index].set(
            jnp.where(valid[:, :, None, None], new_state, previous))
        out = jnp.einsum("bhk,bhkv->bhv", q_now, new_state)
        return states, jnp.where(valid[..., None], out, 0.0)

    final_state, output = lax.scan(step, initial_state.astype(jnp.float32),
                                   (q_t, k_t, v_t, decay_t, beta_t, segments_t))
    return jnp.transpose(output, (2, 1, 0, 3)).astype(query.dtype), final_state


def _fallback(query, key, value, gate, beta, initial_state, a_log, delta_time_bias,
              segment_ids, dout, dfinal_state):
    def objective(q, k, v, g, b, state, a, bias):
        out, final = _fallback_forward(q, k, v, g, b, state, a, bias, segment_ids)
        loss = jnp.sum(out.astype(jnp.float32) * dout.astype(jnp.float32))
        return loss + jnp.sum(final * dfinal_state), (out, final)

    (_, (out, final)), grads = jax.value_and_grad(objective, argnums=tuple(range(8)), has_aux=True)(
        query, key, value, gate, beta, initial_state, a_log, delta_time_bias)
    mask = segment_ids > 0
    grads = (*(g * mask[None, :, :, None] for g in grads[:4]), grads[4] * mask[None, :, :], *grads[5:])
    return (out, final, *grads)


# ----------------------------------------------------------------------------- Pallas kernel
def _kernel(idx_ref, kt_ref, vin_ref, s0_ref, ds0_ref,
            vout_ref, sf_ref, dsi_ref, kout_ref, d_scr, *, tp, kd, vd):
    w = 2 * vd
    lane = lax.broadcasted_iota(jnp.int32, (kd, w), 1)
    left = lane < vd

    sf_ref[...] = s0_ref[...]
    dsi_ref[...] = ds0_ref[...]

    def columns(t):
        tb = t // vd
        tt = t - tb * vd
        gi = jnp.where(left, tt, tt + vd)
        take = lambda i: jnp.take_along_axis(kt_ref[0, tb, i], gi, axis=1, mode="promise_in_bounds")
        return tb, tt, take(0), take(1), take(2)

    def fwd(t, carry):
        n = idx_ref[0, 0, t]
        _, _, dec, kc, qc = columns(t)
        vt = vin_ref[0, t]
        v = vt[0:1]
        beta = vt[2:3]
        d = sf_ref[0, n] * dec
        r = v - jnp.sum(kc * d, axis=0, keepdims=True)
        s2 = d + kc * (beta * r)
        sf_ref[0, n] = s2
        d_scr[t] = d
        vout_ref[0, t, 0:1, :] = jnp.sum(qc * s2, axis=0, keepdims=True)
        vout_ref[0, t, 1:2, :] = r
        return carry

    lax.fori_loop(0, tp, fwd, 0)

    def bwd(i, carry):
        t = tp - 1 - i
        n = idx_ref[0, 0, t]
        tb, tt, dec, kc, qc = columns(t)
        vt = vin_ref[0, t]
        dout = vt[1:2]
        beta = vt[2:3]
        r = vout_ref[0, t, 1:2, :]
        d = d_scr[t]
        dnew = dsi_ref[0, n] + qc * dout
        g = jnp.sum(kc * dnew, axis=0, keepdims=True)
        bg = beta * g
        ddec = dnew - kc * bg
        dsi_ref[0, n] = dec * ddec
        vout_ref[0, t, 2:3, :] = g
        sel_a = lane == tt
        sel_b = lane == tt + vd
        prods = (dnew * (beta * r) - d * bg, d * ddec, d * dout)
        for j, x in enumerate(prods):
            ca = jnp.sum(x[:, :vd], axis=1, keepdims=True)
            cb = jnp.sum(x[:, vd:], axis=1, keepdims=True)
            cur = kout_ref[0, tb, j]
            kout_ref[0, tb, j] = jnp.where(sel_a, ca, jnp.where(sel_b, cb, cur))
        return carry

    lax.fori_loop(0, tp, bwd, 0)


def _l2_backward(x, rstd, grad):
    return rstd * grad - x * (rstd * rstd * rstd) * jnp.sum(grad * x, axis=-1, keepdims=True)


def run(query, key, value, gate, beta, initial_state, a_log, delta_time_bias,
        segment_ids, dout, dfinal_state):
    heads, batch, time, kd = query.shape
    vd = value.shape[-1]
    nseg = initial_state.shape[1]
    if heads % 2 or vd > 64 or vd % 8 or kd % 8:
        return _fallback(query, key, value, gate, beta, initial_state, a_log, delta_time_bias,
                         segment_ids, dout, dfinal_state)
    h2 = heads // 2
    pairs = batch * h2
    w = 2 * vd
    tb = -(-time // vd)
    tp = tb * vd
    pad = tp - time
    f32 = jnp.float32
    scale = kd ** -0.5

    valid = (segment_ids > 0) & (segment_ids <= nseg)  # [B, T]
    vmask = valid[None, :, :, None]
    idx = jnp.clip(segment_ids.astype(jnp.int32) - 1, 0, nseg - 1)

    q = query.astype(f32)
    k = key.astype(f32)
    q_rstd = lax.rsqrt(jnp.sum(q * q, axis=-1, keepdims=True) + 1e-6)
    k_rstd = lax.rsqrt(jnp.sum(k * k, axis=-1, keepdims=True) + 1e-6)
    qs = jnp.where(vmask, q * (q_rstd * scale), 0.0)
    kn = jnp.where(vmask, k * k_rstd, 0.0)
    ea = jnp.exp(a_log.astype(f32)).reshape(heads, 1, 1, 1)
    z = ea * (gate.astype(f32) + delta_time_bias.astype(f32).reshape(heads, 1, 1, kd))
    sig = jax.nn.sigmoid(z)
    dec = jnp.where(vmask, jnp.exp(_LOWER_BOUND * sig), 1.0)
    beta32 = beta.astype(f32)
    v32 = value.astype(f32)
    dout32 = dout.astype(f32)

    def pad_t(x, axis, cval=0.0):
        if pad == 0:
            return x
        cfg = [(0, 0)] * x.ndim
        cfg[axis] = (0, pad)
        return jnp.pad(x, cfg, constant_values=cval)

    # K-vectors, time on lanes: [pair, tblock, quantity, k, (head-in-pair, t mod V)]
    kt = jnp.stack([pad_t(dec, 2, 1.0), pad_t(kn, 2), pad_t(qs, 2)])  # [3, H, B, Tp, K]
    kt = kt.reshape(3, h2, 2, batch, tb, vd, kd)
    kt = jnp.transpose(kt, (3, 1, 4, 0, 6, 2, 5)).reshape(pairs, tb, 3, kd, w)
    # V-vectors as rows: [pair, t, quantity, (head-in-pair, v)]
    vin = jnp.stack([v32, dout32, jnp.broadcast_to(beta32[..., None], v32.shape)])  # [3, H, B, T, V]
    vin = pad_t(vin, 3).reshape(3, h2, 2, batch, tp, vd)
    vin = jnp.transpose(vin, (3, 1, 4, 0, 2, 5)).reshape(pairs, tp, 3, w)

    def state_in(s):  # [B, N, H, K, V] -> [pair, N, K, (j, v)]
        s = s.astype(f32).reshape(batch, nseg, h2, 2, kd, vd)
        return jnp.transpose(s, (0, 2, 1, 4, 3, 5)).reshape(pairs, nseg, kd, w)

    def state_out(s):
        s = s.reshape(batch, h2, nseg, kd, 2, vd)
        return jnp.transpose(s, (0, 2, 1, 4, 3, 5)).reshape(batch, nseg, heads, kd, vd)

    idx_p = jnp.broadcast_to(pad_t(idx, 1)[:, None, :], (batch, h2, tp)).reshape(pairs, 1, tp)

    interpret = {} if jax.default_backend() == "tpu" else {"interpret": pltpu.InterpretParams()}
    vout, sf, dsi, kout = pl.pallas_call(
        functools.partial(_kernel, tp=tp, kd=kd, vd=vd),
        grid=(pairs,),
        in_specs=[
            pl.BlockSpec((1, 1, tp), lambda p: (p, 0, 0), memory_space=pltpu.SMEM),
            pl.BlockSpec((1, tb, 3, kd, w), lambda p: (p, 0, 0, 0, 0)),
            pl.BlockSpec((1, tp, 3, w), lambda p: (p, 0, 0, 0)),
            pl.BlockSpec((1, nseg, kd, w), lambda p: (p, 0, 0, 0)),
            pl.BlockSpec((1, nseg, kd, w), lambda p: (p, 0, 0, 0)),
        ],
        out_specs=[
            pl.BlockSpec((1, tp, 3, w), lambda p: (p, 0, 0, 0)),
            pl.BlockSpec((1, nseg, kd, w), lambda p: (p, 0, 0, 0)),
            pl.BlockSpec((1, nseg, kd, w), lambda p: (p, 0, 0, 0)),
            pl.BlockSpec((1, tb, 3, kd, w), lambda p: (p, 0, 0, 0, 0)),
        ],
        out_shape=[
            jax.ShapeDtypeStruct((pairs, tp, 3, w), f32),
            jax.ShapeDtypeStruct((pairs, nseg, kd, w), f32),
            jax.ShapeDtypeStruct((pairs, nseg, kd, w), f32),
            jax.ShapeDtypeStruct((pairs, tb, 3, kd, w), f32),
        ],
        scratch_shapes=[pltpu.VMEM((tp, kd, w), f32)],
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=48 * 1024 * 1024),
        **interpret,
    )(idx_p, kt, vin, state_in(initial_state), state_in(dfinal_state))

    # back to [quantity, H, B, T, ...]
    vout = vout.reshape(batch, h2, tp, 3, 2, vd)
    vout = jnp.transpose(vout, (3, 1, 4, 0, 2, 5)).reshape(3, heads, batch, tp, vd)[:, :, :, :time]
    kout = kout.reshape(batch, h2, tb, 3, kd, 2, vd)
    kout = jnp.transpose(kout, (3, 1, 5, 0, 2, 6, 4)).reshape(3, heads, batch, tp, kd)[:, :, :, :time]
    out, r, g = vout[0], vout[1], vout[2]
    dkn, dld, dqd = kout[0], kout[1], kout[2]

    bdt = query.dtype
    dvalue = beta32[..., None] * g
    dbeta = jnp.sum(g * r, axis=-1)
    dq_scaled = dqd + (beta32 * jnp.sum(r * dout32, axis=-1))[..., None] * kn
    dq = jnp.where(vmask, _l2_backward(q, q_rstd, dq_scaled * scale), 0.0)
    dk = jnp.where(vmask, _l2_backward(k, k_rstd, dkn), 0.0)
    dz = jnp.where(vmask, (_LOWER_BOUND * dld) * (sig * (1.0 - sig)), 0.0)
    du = ea * dz
    da_log = jnp.sum(dz * z, axis=(1, 2, 3)).astype(a_log.dtype)
    dbias = jnp.sum(du, axis=(1, 2)).reshape(-1).astype(delta_time_bias.dtype)

    return (
        out.astype(bdt),
        state_out(sf).astype(initial_state.dtype),
        dq.astype(bdt),
        dk.astype(bdt),
        dvalue.astype(value.dtype),
        du.astype(gate.dtype),
        dbeta.astype(beta.dtype),
        state_out(dsi).astype(initial_state.dtype),
        da_log,
        dbias,
    )

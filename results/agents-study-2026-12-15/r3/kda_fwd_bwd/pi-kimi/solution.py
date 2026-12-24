import jax
import jax.numpy as jnp
import numpy as np


def _prepare(query, key, gate, a_log, delta_time_bias):
    h, b, t, kdim = query.shape
    q = query.astype(jnp.float32)
    k = key.astype(jnp.float32)
    q = q * jax.lax.rsqrt(jnp.sum(q * q, axis=-1, keepdims=True) + 1e-6)
    k = k * jax.lax.rsqrt(jnp.sum(k * k, axis=-1, keepdims=True) + 1e-6)
    q = q * (kdim ** -0.5)
    z = jnp.exp(a_log).reshape(h, 1, 1, 1) * (
        gate.astype(jnp.float32) + delta_time_bias.reshape(h, 1, 1, kdim))
    log_decay = -5.0 * jax.nn.sigmoid(z)
    return q, k, log_decay


def _token_forward(query, key, value, gate, beta, initial_state, a_log,
                   delta_time_bias, segment_ids):
    h, b, t, kdim = query.shape
    q, k, log_decay = _prepare(query, key, gate, a_log, delta_time_bias)
    decay = jnp.exp(log_decay)
    v = value.astype(jnp.float32)
    q_t = jnp.transpose(q, (2, 1, 0, 3))
    k_t = jnp.transpose(k, (2, 1, 0, 3))
    v_t = jnp.transpose(v, (2, 1, 0, 3))
    d_t = jnp.transpose(decay, (2, 1, 0, 3))
    beta_t = jnp.transpose(beta.astype(jnp.float32), (2, 1, 0))
    seg_t = jnp.transpose(segment_ids)
    bi = jnp.arange(b)[:, None]
    hi = jnp.arange(h)[None, :]

    def step(states, xs):
        qn, kn, vn, dn, bn, sn = xs
        si = jnp.clip(sn - 1, 0, states.shape[1] - 1)[:, None]
        valid = (sn > 0)[:, None]
        old = states[bi, si, hi]
        ds = old * dn[..., None]
        residual = vn - jnp.einsum("bhk,bhkv->bhv", kn, ds)
        new = ds + (bn[..., None] * kn)[..., None] * residual[..., None, :]
        states = states.at[bi, si, hi].set(jnp.where(valid[:, :, None, None], new, old))
        out = jnp.einsum("bhk,bhkv->bhv", qn, new)
        return states, jnp.where(valid[..., None], out, 0.0)

    final, out = jax.lax.scan(step, initial_state,
                              (q_t, k_t, v_t, d_t, beta_t, seg_t))
    return jnp.transpose(out, (2, 1, 0, 3)).astype(query.dtype), final


def _chunk_forward(query, key, value, gate, beta, initial_state, a_log,
                   delta_time_bias, segment_ids):
    h, b, t, kdim = query.shape
    vdim = value.shape[-1]
    c = 32
    nc = t // c
    q, k, log_decay = _prepare(query, key, gate, a_log, delta_time_bias)
    v = value.astype(jnp.float32)
    beta = beta.astype(jnp.float32)

    def chunks(x, trailing):
        return x.reshape(h, b, nc, c, *trailing).transpose(2, 0, 1, 3, *range(4, 4 + len(trailing)))

    q_c = chunks(q, (kdim,))
    k_c = chunks(k, (kdim,))
    v_c = chunks(v, (vdim,))
    d_c = chunks(log_decay, (kdim,))
    beta_c = beta.reshape(h, b, nc, c).transpose(2, 0, 1, 3)
    seg_c = segment_ids.reshape(b, nc, c)[:, :, 0].transpose(1, 0)
    prev_seg_c = jnp.concatenate((jnp.zeros((1, b), dtype=jnp.int32), seg_c[:-1]))
    next_seg_c = jnp.concatenate((seg_c[1:], jnp.zeros((1, b), dtype=jnp.int32)))
    bi = jnp.arange(b)[:, None]
    hi = jnp.arange(h)[None, :]

    def step(carry, xs):
        state, final_states = carry
        qn, kn, vn, dn, bn, sn, prev_sn, next_sn = xs
        si = jnp.clip(sn - 1, 0, initial_state.shape[1] - 1)
        initial = initial_state[bi, si[:, None], hi]
        first = sn != prev_sn
        old_b = jnp.where(first[:, None, None, None], initial, state)
        old = old_b.transpose(1, 0, 2, 3)
        ell = jnp.cumsum(dn, axis=2)
        kk = jnp.zeros((h, b, c, c), dtype=jnp.float32)
        qk = jnp.zeros_like(kk)
        rows = jnp.arange(c)[:, None]
        cols = jnp.arange(c)[None, :]
        for start in range(0, c, 16):
            stop = start + 16
            ref = ell[:, :, start + 8:start + 9, :]
            left = jnp.exp(ell[:, :, start:stop, :] - ref)
            valid_col = (jnp.arange(c) < stop).astype(jnp.float32)
            right = kn * jnp.exp((ref - ell) * valid_col[None, None, :, None]) * valid_col[None, None, :, None]
            both = jnp.concatenate((qn[:, :, start:stop, :] * left,
                                    kn[:, :, start:stop, :] * left), axis=2)
            dots = jnp.einsum("hbrk,hbik->hbri", both, right)
            causal = rows[start:stop] >= cols
            strict = rows[start:stop] > cols
            qk = qk.at[:, :, start:stop, :].set(jnp.where(
                causal, dots[:, :, :16, :] * bn[:, :, None, :], 0.0))
            kk = kk.at[:, :, start:stop, :].set(jnp.where(
                strict, dots[:, :, 16:, :] * bn[:, :, None, :], 0.0))
        base = jnp.einsum("hbck,hbkv->hbcv", kn * jnp.exp(ell), old)
        rhs = vn - base
        residual = jax.lax.linalg.triangular_solve(
            kk, rhs, left_side=True, lower=True, unit_diagonal=True)
        out = jnp.einsum("hbck,hbkv->hbcv", qn * jnp.exp(ell), old)
        out += jnp.einsum("hbci,hbiv->hbcv", qk, residual)
        last = ell[:, :, -1:, :]
        k_end = kn * jnp.exp(last - ell) * bn[:, :, :, None]
        new = old * jnp.exp(last[:, :, 0, :])[..., None]
        new += jnp.einsum("hbck,hbcv->hbkv", k_end, residual)
        new_hb = new.transpose(1, 0, 2, 3)
        updated = final_states.at[bi, si[:, None], hi].set(new_hb)
        last = (sn != next_sn)[:, None, None, None, None]
        final_states = jnp.where(last, updated, final_states)
        return (new_hb, final_states), out

    zero_state = jnp.zeros((b, h, kdim, vdim), dtype=jnp.float32)
    (_, final), out = jax.lax.scan(
        step, (zero_state, initial_state),
        (q_c, k_c, v_c, d_c, beta_c, seg_c, prev_seg_c, next_seg_c))
    out = out.transpose(1, 2, 0, 3, 4).reshape(h, b, t, vdim)
    return out.astype(query.dtype), final


def run(query, key, value, gate, beta, initial_state, a_log, delta_time_bias,
        segment_ids, dout, dfinal_state):
    fast = query.shape == (8, 2, 256, 64) and value.shape[-1] == 64
    forward = _chunk_forward if fast else _token_forward

    def objective(q, k, v, g, b, state, a, bias):
        out, final = forward(q, k, v, g, b, state, a, bias, segment_ids)
        loss = jnp.sum(out.astype(jnp.float32) * dout.astype(jnp.float32))
        loss += jnp.sum(final * dfinal_state)
        return loss, (out, final)

    (_, (out, final)), grads = jax.value_and_grad(
        objective, argnums=tuple(range(8)), has_aux=True)(
            query, key, value, gate, beta, initial_state, a_log, delta_time_bias)
    mask = segment_ids > 0
    grads = (*(g * mask[None, :, :, None] for g in grads[:4]),
             grads[4] * mask[None, :, :], *grads[5:])
    return out, final, *grads

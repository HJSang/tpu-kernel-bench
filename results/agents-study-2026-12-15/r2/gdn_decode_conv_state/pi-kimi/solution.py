import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _kernel(qkv, b, a, old_conv, old_state, weight, bias, a_log, dt_bias,
            starts, slots, distribution, seq_lens, out, new_conv, new_state):
    slot = pl.program_id(0)
    h = pl.program_id(1)
    n_reqs = slots.shape[0]
    n_v = b.shape[1]
    n_kq = (qkv.shape[1] - n_v * 128) // 256
    repeat = n_v // n_kq
    key_dim = n_kq * 128
    ids = jnp.arange(n_reqs, dtype=jnp.int32)
    match = slots[...] == slot
    active = jnp.any(match)
    req = jnp.sum(jnp.where(match, ids, 0), dtype=jnp.int32)
    start = starts[req]
    end = starts[req + 1]
    length = jnp.where(active, end - start, 0)
    fresh = (seq_lens[req] - (end - start)) <= 0

    state = old_state[slot, h, :, :].astype(jnp.float32)
    state = jnp.where(active & fresh, jnp.zeros_like(state), state)

    qh = h // repeat
    qch = qh * 128
    kch = key_dim + qh * 128
    vch = 2 * key_dim + h * 128

    def get_history(ch):
        x = old_conv[slot, :, pl.ds(ch, 128)].astype(jnp.float32)
        return (jnp.where(fresh, 0.0, x[0]),
                jnp.where(fresh, 0.0, x[1]),
                jnp.where(fresh, 0.0, x[2]))

    qh0, qh1, qh2 = get_history(qch)
    kh0, kh1, kh2 = get_history(kch)
    vh0, vh1, vh2 = get_history(vch)

    # The final request also initializes the static bucket's padding rows.
    def clear_output(_):
        def clear_row(token, _):
            out[token, pl.ds(h * 128, 128)] = jnp.zeros(
                (128,), dtype=jnp.float32).astype(out.dtype)
            return 0
        return lax.fori_loop(end, qkv.shape[0], clear_row, jnp.int32(0))
    lax.cond(active & (req == n_reqs - 1), clear_output,
             lambda _: jnp.int32(0), operand=None)

    alog = a_log[h].astype(jnp.float32)
    dt = dt_bias[h].astype(jnp.float32)

    def token_inputs(token, histories):
        qh0, qh1, qh2, kh0, kh1, kh2, vh0, vh1, vh2 = histories
        def activate(ch, h0, h1, h2):
            x = qkv[token, pl.ds(ch, 128)].astype(jnp.float32)
            w = weight[pl.ds(ch, 128), 0, :].astype(jnp.float32)
            z = (bias[pl.ds(ch, 128)].astype(jnp.float32)
                 + w[:, 0] * h0 + w[:, 1] * h1 + w[:, 2] * h2 + w[:, 3] * x)
            return z * jax.nn.sigmoid(z), x
        q, qx = activate(qch, qh0, qh1, qh2)
        k, kx = activate(kch, kh0, kh1, kh2)
        v, vx = activate(vch, vh0, vh1, vh2)
        q = q * lax.rsqrt(jnp.sum(q * q) + 1e-6) * (128.0 ** -0.5)
        k = k * lax.rsqrt(jnp.sum(k * k) + 1e-6)
        beta = jax.nn.sigmoid(b[token, h].astype(jnp.float32))
        softplus = jax.nn.softplus(a[token, h].astype(jnp.float32) + dt)
        decay = jnp.exp(-jnp.exp(alog) * softplus)
        histories = (qh1, qh2, qx, kh1, kh2, kx, vh1, vh2, vx)
        return q, k, v, beta, decay, histories

    def body(t, carry):
        state = carry[0]
        token = start + t
        q, k, v, beta, decay, histories = token_inputs(token, carry[1:])
        qk = jnp.stack((q, k), axis=0)
        qs_ks = lax.dot(qk.astype(qkv.dtype), state.astype(qkv.dtype),
                        precision=lax.Precision.HIGHEST,
                        preferred_element_type=jnp.float32)
        v_new = beta * (v - decay * qs_ks[1])
        result = decay * qs_ks[0] + jnp.sum(q * k) * v_new
        out[token, pl.ds(h * 128, 128)] = result.astype(out.dtype)
        state = state * decay + k[:, None] * v_new[None, :]
        return (state,) + histories

    def pair_body(t, carry):
        state = carry[0]
        token = start + 2 * t
        q0, k0, v0, beta0, d0, hist0 = token_inputs(token, carry[1:])
        q1, k1, v1, beta1, d1, hist1 = token_inputs(token + 1, hist0)
        qk = jnp.stack((q0, k0, q1, k1), axis=0)
        products = lax.dot(qk.astype(qkv.dtype), state.astype(qkv.dtype),
                           precision=lax.Precision.HIGHEST,
                           preferred_element_type=jnp.float32)
        vn0 = beta0 * (v0 - d0 * products[1])
        out[token, pl.ds(h * 128, 128)] = (
            d0 * products[0] + jnp.sum(q0 * k0) * vn0).astype(out.dtype)
        k0v0 = jnp.sum(k1 * k0) * vn0
        k_state1 = d0 * products[3] + k0v0
        q_state1 = d0 * products[2] + jnp.sum(q1 * k0) * vn0
        vn1 = beta1 * (v1 - d1 * k_state1)
        out[token + 1, pl.ds(h * 128, 128)] = (
            d1 * q_state1 + jnp.sum(q1 * k1) * vn1).astype(out.dtype)
        state = (state * (d0 * d1)
                 + (d1 * k0)[:, None] * vn0[None, :]
                 + k1[:, None] * vn1[None, :])
        return (state,) + hist1

    def quad_body(t, carry):
        state = carry[0]
        token = start + 4 * t
        qs, ks, vs, betas, decays = [], [], [], [], []
        histories = carry[1:]
        for i in range(4):
            q, k, v, beta, decay, histories = token_inputs(token + i, histories)
            qs.append(q)
            ks.append(k)
            vs.append(v)
            betas.append(beta)
            decays.append(decay)
        qk = jnp.stack((qs[0], ks[0], qs[1], ks[1],
                        qs[2], ks[2], qs[3], ks[3]), axis=0)
        products = lax.dot(qk.astype(qkv.dtype), state.astype(qkv.dtype),
                           precision=lax.Precision.HIGHEST,
                           preferred_element_type=jnp.float32)
        vns = []
        for i in range(4):
            before = jnp.float32(1.0)
            for j in range(i):
                before = before * decays[j]
            k_state = before * products[2 * i + 1]
            q_state = before * products[2 * i]
            for j in range(i):
                between = jnp.float32(1.0)
                for m in range(j + 1, i):
                    between = between * decays[m]
                k_state = k_state + between * jnp.sum(ks[i] * ks[j]) * vns[j]
                q_state = q_state + between * jnp.sum(qs[i] * ks[j]) * vns[j]
            vn = betas[i] * (vs[i] - decays[i] * k_state)
            vns.append(vn)
            result = decays[i] * q_state + jnp.sum(qs[i] * ks[i]) * vn
            out[token + i, pl.ds(h * 128, 128)] = result.astype(out.dtype)
        total_decay = decays[0] * decays[1] * decays[2] * decays[3]
        weighted_vns = []
        for j in range(4):
            after = jnp.float32(1.0)
            for m in range(j + 1, 4):
                after = after * decays[m]
            weighted_vns.append(after * vns[j])
        update = lax.dot(jnp.stack(ks).transpose().astype(qkv.dtype),
                         jnp.stack(weighted_vns).astype(qkv.dtype),
                         precision=lax.Precision.HIGHEST,
                         preferred_element_type=jnp.float32)
        state = state * total_decay + update
        return (state,) + histories

    initial = (state, qh0, qh1, qh2, kh0, kh1, kh2, vh0, vh1, vh2)
    quads = length // 4
    carry = lax.fori_loop(0, quads, quad_body, initial)
    carry = lax.cond((length % 4) >= 2,
                     lambda c: pair_body(2 * quads, c),
                     lambda c: c, carry)
    carry = lax.cond((length % 2) == 1,
                     lambda c: body(length - 1, c),
                     lambda c: c, carry)
    new_state[slot, h, :, :] = carry[0]

    def store3(ch, x0, x1, x2):
        new_conv[slot, :, pl.ds(ch, 128)] = jnp.stack((x0, x1, x2))

    def store_v(_):
        store3(vch, carry[7], carry[8], carry[9])
        return 0
    lax.cond(active, store_v, lambda _: jnp.int32(0), operand=None)
    def store_qk(_):
        store3(qch, carry[1], carry[2], carry[3])
        store3(kch, carry[4], carry[5], carry[6])
        return 0
    lax.cond(active & ((h % repeat) == 0), store_qk,
             lambda _: jnp.int32(0), operand=None)

    # Inactive slots need their convolution state copied just once.
    def copy_conv(_):
        new_conv[slot, :, :] = old_conv[slot, :, :]
        return 0
    lax.cond((h == 0) & ~active, copy_conv,
             lambda _: jnp.int32(0), operand=None)


def run(qkv, b, a, conv_state, recurrent_state, conv_weight, conv_bias,
        a_log, dt_bias, query_start_loc, state_indices, distribution, seq_lens):
    n_v = recurrent_state.shape[1]
    shapes = (jax.ShapeDtypeStruct(qkv.shape[:1] + (n_v * 128,), qkv.dtype),
              jax.ShapeDtypeStruct(conv_state.shape, conv_state.dtype),
              jax.ShapeDtypeStruct(recurrent_state.shape, recurrent_state.dtype))
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        _kernel,
        grid=(recurrent_state.shape[0], n_v),
        out_shape=shapes,
        **kwargs,
    )(qkv, b, a, conv_state, recurrent_state, conv_weight, conv_bias,
      a_log, dt_bias, query_start_loc, state_indices, distribution, seq_lens)

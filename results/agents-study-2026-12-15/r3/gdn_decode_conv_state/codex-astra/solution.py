"""Gated delta decode and ragged chunked prefill for TPU."""

import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _norm(x):
    return x * lax.rsqrt(jnp.sum(x * x, axis=-1, keepdims=True) + 1.e-6)


def _mm(x, y, left=2, right=1):
    return lax.dot_general(
        x, y, (((left,), (right,)), ((0,), (0,))),
        preferred_element_type=jnp.float32,
    )


def _move_axis(x, src, dst, size):
    # Transpose into a singleton dimension. The reduction's result can
    # stay replicated across lanes for a following elementwise operation.
    shape = list(x.shape)
    shape[dst] = size
    r = lax.broadcasted_iota(jnp.int32, shape, src)
    c = lax.broadcasted_iota(jnp.int32, shape, dst)
    return jnp.sum(jnp.where(r == c, x, 0.), axis=src, keepdims=True)


def _conv(rows, w, bias):
    n = rows.shape[0] - 3
    z = bias
    for i in range(4):
        z = z + rows[i:i + n] * w[i:i + 1]
    return jax.nn.silu(z)


def _decode(x, beta, decay, history, state, w, bias, continuing):
    h = state.shape[0]
    groups = (x.shape[-1] // 128 - h) // 2
    repeat = h // groups
    rows = jnp.concatenate((jnp.where(continuing, history, 0.), x), axis=0)
    z = _conv(rows, w, bias)[0]

    def heads(first, count):
        return jnp.stack([z[:, i * 128:(i + 1) * 128]
                          for i in range(first, first + count)])

    q = _norm(heads(0, groups)) * (128 ** -0.5)
    k = _norm(heads(groups, groups))
    v = heads(2 * groups, h)
    kq = jnp.repeat(jnp.concatenate((k, q), axis=1), repeat, axis=0)
    proj = _mm(kq, state)
    # Fold initial-state masking into the gate, so the large matrix can
    # go directly to the MXU. Only the final update needs a scaled matrix.
    d = _move_axis(jnp.where(continuing, decay, 0.), 2, 0, h)
    b = _move_axis(beta, 2, 0, h)
    delta = b * (v - d * proj[:, :1])
    qk = jnp.repeat(jnp.sum(q * k, axis=2, keepdims=True), repeat, axis=0)
    out = d * proj[:, 1:] + qk * delta
    kt = jnp.repeat(_move_axis(k, 2, 1, 128), repeat, axis=0)
    return out[:, 0, :], rows[1:], state * d + kt * delta


def _solve(power, rhs):
    # Solve U = rhs + P U. Strict triangularity gives P**n = 0, so
    # (I-P)^-1 is the finite product (I+P)(I+P^2)(I+P^4) ...
    n = power.shape[1]
    for _ in range(n.bit_length() - 2):
        both = _mm(power, jnp.concatenate((power, rhs), axis=2))
        power = both[:, :, :n]
        rhs = rhs + both[:, :, n:]
    return rhs + _mm(power, rhs)


def _chunk(q, k, v, beta, log_d, state, size):
    h, n, _ = v.shape
    repeat = h // q.shape[0]
    valid = lax.broadcasted_iota(jnp.int32, (n, 128), 0) < size
    beta = _move_axis(jnp.where(valid, beta, 0.)[None], 2, 0, h)
    log_d = jnp.where(valid, log_d, 0.)
    prefix = [log_d[:1]]
    for i in range(1, n):
        prefix.append(prefix[-1] + log_d[i:i + 1])
    g = _move_axis(jnp.concatenate(prefix, axis=0)[None], 2, 0, h)
    gt = _move_axis(g, 1, 2, n)
    i = lax.broadcasted_iota(jnp.int32, (h, n, n), 1)
    j = lax.broadcasted_iota(jnp.int32, (h, n, n), 2)
    decay = jnp.exp(jnp.where(i >= j, g - gt, -jnp.inf))
    start = jnp.exp(g)
    end = jnp.exp(g[:, -1:] - g)

    q = _norm(q) * (128 ** -0.5)
    k = _norm(k)
    kq = jnp.concatenate((k, q), axis=1)
    gram = _mm(kq, k, right=2)
    kk = jnp.repeat(gram[:, :n], repeat, axis=0)
    qk = jnp.repeat(gram[:, n:], repeat, axis=0)
    proj = _mm(jnp.repeat(kq, repeat, axis=0), state)
    # After expanding S along time, the contribution of delta[j] to
    # delta[i] is -beta[i] * exp(g[i]-g[j]) * dot(k[i], k[j]).
    p = jnp.where(i > j, -beta * decay * kk, 0.)
    delta = _solve(p, beta * (v - start * proj[:, :n]))
    out = start * proj[:, n:] + _mm(qk * decay, delta)
    update = _mm(jnp.repeat(k, repeat, axis=0) * end, delta, left=1)
    return jnp.where(valid[None], out, 0.), state * start[:, -1:] + update


def _as_rows(ref):
    # The TPU interpreter cannot reshape a reference before indexing it.
    # Materialize its contents first there, keeping the same indexing.
    if jax.default_backend() != "tpu":
        ref = ref[...]
    return ref.reshape(1, -1, 128)


def _prefill(start, length, x_ref, beta_ref, g_ref, w, bias, y_ref,
             hist_ref, s_ref, raw_ref, act_ref):
    n, _, width = act_ref.shape
    h = s_ref.shape[0]
    cols = width // 128
    groups = (cols - h) // 2

    @pl.loop(0, pl.cdiv(length, n))
    def tile(t):
        offset = start + t * n
        size = jnp.minimum(n, length - t * n)
        span = pl.ds(offset, n)
        rows = jnp.concatenate((hist_ref[...], x_ref[span]), axis=0)
        raw_ref[...] = rows
        hist_ref[...] = raw_ref[pl.ds(size, 3)]
        act_ref[...] = _conv(rows, w, bias)

        # Compact convolution rows become [head, time, 128] via strided
        # VMEM loads. No HBM intermediate or per-head transpose is needed.
        flat = _as_rows(act_ref)

        def heads(first, count):
            return jnp.stack([flat[0, i::cols] for i in range(first, first + count)])

        q, k, v = heads(0, groups), heads(groups, groups), heads(2 * groups, h)
        beta = _as_rows(beta_ref)[0, span]
        g = _as_rows(g_ref)[0, span]
        out, next_state = _chunk(q, k, v, beta, g, s_ref[...], size)
        s_ref[...] = next_state
        # A short tile writes zeros past the request. Later requests run in
        # order and replace any such rows belonging to them.
        y_ref[span] = out.swapaxes(0, 1).astype(y_ref.dtype)


def _kernel(schedule, starts, lengths, x, b, a, a_log, dt_bias, w, bias,
            hist, state, y, new_hist, new_state, beta, gates, *scratch):
    del schedule
    req = pl.program_id(0)
    requests = lengths.shape[0]
    mixed = bool(scratch)

    # Gate inputs are small enough to process the whole bucket at once.
    # Scratch and the single output block persist across the ordered grid.
    @pl.when(req == 0)
    def prepare():
        b_vals = jax.nn.sigmoid(b[...].astype(jnp.float32))
        a_vals = a[...].astype(jnp.float32) + dt_bias[...].astype(jnp.float32)
        g = -jnp.exp(a_log[...]) * jax.nn.softplus(a_vals)
        if not mixed:
            g = jnp.exp(g)
        padding = ((0, beta.shape[0] - b.shape[0]), (0, 128 - b.shape[1]))
        beta[...] = jnp.pad(b_vals, padding)[:, None, :]
        gates[...] = jnp.pad(g, padding)[:, None, :]
        if mixed:
            y[...] = jnp.zeros(y.shape, y.dtype)

    @pl.when(req < requests)
    def active():
        if mixed:
            start = starts[req]
            length = starts[req + 1] - start
        else:
            start = req
            length = 1
        continuing = lengths[req] > length

        def decode():
            span = pl.ds(start, 1)
            d = gates[span]
            if mixed:
                d = jnp.exp(d)
            out, nh, ns = _decode(x[span], beta[span], d, hist[...],
                                  state[...], w[...], bias[...], continuing)
            y[start] = out.astype(y.dtype)
            new_hist[...] = nh
            new_state[...] = ns

        if mixed:
            pl.when(length == 1)(decode)

            @pl.when(length != 1)
            def prefill():
                new_hist[...] = jnp.where(continuing, hist[...], 0.)
                new_state[...] = jnp.where(continuing, state[...], 0.)
                _prefill(start, length, x, beta, gates, w[...], bias[...],
                         y, new_hist, new_state, *scratch)
        else:
            decode()

    @pl.when(req >= requests)
    def copy_unused():
        new_hist[...] = hist[...]
        new_state[...] = state[...]


def _slot_order(indices, slots):
    # Issue one read and one write for *every* slot, including the slots
    # that are simply copied. Requests stay in token order.
    if slots == indices.size + 1:
        unused = (slots * (slots - 1) // 2 - jnp.sum(indices))[None]
    else:
        taken = jnp.any(jnp.arange(slots)[:, None] == indices[None, :], axis=1)
        unused = jnp.nonzero(~taken, size=slots - indices.size)[0]
    return jnp.concatenate((indices, unused))


def run(qkv, b, a, conv_state, recurrent_state, conv_weight, conv_bias,
        a_log, dt_bias, query_start_loc, state_indices, distribution, seq_lens):
    # The contract sets the valid count to len(state_indices). The starts
    # already give the decode/prefill split via the individual lengths.
    del distribution
    # With one valid, positive-length request per row no prefill can fit.
    tokens, width = qkv.shape
    slots, h = recurrent_state.shape[:2]
    mixed = tokens != state_indices.size
    chunk = 128 if mixed else 1
    # Allow an aligned-size chunk to start at any valid token.
    padded = tokens + chunk - 1
    schedule = _slot_order(state_indices, slots)
    history = conv_state.reshape(slots, 3, 1, width)
    x = jnp.pad(qkv.astype(jnp.float32), ((0, chunk - 1), (0, 0)))
    w = conv_weight.transpose(2, 1, 0).astype(jnp.float32)
    bias = conv_bias.astype(jnp.float32).reshape(1, 1, width)

    def by_slot(i, order, *_):
        return order[i], 0, 0, 0

    hs = pl.BlockSpec((None, 3, 1, width), by_slot)
    ss = pl.BlockSpec((None, h, 128, 128), by_slot)
    whole = pl.BlockSpec()
    scratch = ()
    if mixed:
        scratch = (pltpu.VMEM((chunk + 3, 1, width), jnp.float32),
                   pltpu.VMEM((chunk, 1, width), jnp.float32))
    scratch = (pltpu.VMEM((padded, 1, 128), jnp.float32),
               pltpu.VMEM((padded, 1, 128), jnp.float32)) + scratch
    grid = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=3, grid=(slots,),
        in_specs=(whole, whole, whole, whole, whole, whole, whole, hs, ss),
        out_specs=(whole, hs, ss), scratch_shapes=scratch,
    )
    interpret = {} if jax.default_backend() == "tpu" else dict(
        interpret=pltpu.InterpretParams())
    y, nh, ns = pl.pallas_call(
        _kernel, grid_spec=grid,
        out_shape=(jax.ShapeDtypeStruct((padded, h, 128), qkv.dtype),
                   jax.ShapeDtypeStruct(history.shape, history.dtype),
                   jax.ShapeDtypeStruct(recurrent_state.shape, recurrent_state.dtype)),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",), disable_bounds_checks=True),
        name="gdn_mixed" if mixed else "gdn_decode", **interpret,
    )(schedule, query_start_loc, seq_lens, x[:, None, :], b, a, a_log,
      dt_bias, w, bias, history, recurrent_state)
    return y[:tokens].reshape(tokens, h * 128), nh.reshape(conv_state.shape), ns

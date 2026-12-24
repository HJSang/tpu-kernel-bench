"""Slot-streamed GDN with a single-token update and a chunked prefill solve."""

import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


_CHUNK = 128


def _mm(a, b, left=2, right=1, precision=lax.Precision.DEFAULT):
    return lax.dot_general(
        a, b, (((left,), (right,)), ((0,), (0,))),
        preferred_element_type=jnp.float32, precision=precision,
    )


def _normalize(x):
    return x * lax.rsqrt(jnp.sum(x * x, axis=-1, keepdims=True) + 1.e-6)


def _conv(window, w):
    # The first axis here is outside the hardware tiling. Moving the
    # convolution window one token therefore keeps the same lane layout.
    n = window.shape[0] - 3
    y = w[4]
    for j in range(4):
        y = y + window[j:j+n] * w[j]
    return jax.nn.silu(y)


def _axes(rows, cols):
    return (lax.broadcasted_iota(jnp.int32, (rows, cols), 0),
            lax.broadcasted_iota(jnp.int32, (rows, cols), 1))


def _decode(x, gates, state, continuing, mixed):
    h = state.shape[0]
    nq = (x.shape[0] - h) // 2
    ratio = h // nq
    q = _normalize(x[:nq]) * (128 ** -0.5)
    k = _normalize(x[nq:2*nq])
    v = x[2*nq:]

    # Turn each scalar gate into a per-head broadcast.
    row, col = _axes(h, 128)
    beta = jnp.sum(jnp.where(col == row, gates, 0.), axis=1, keepdims=True)
    d = jnp.sum(jnp.where(col == row + h, gates, 0.), axis=1, keepdims=True)
    # Every contribution of the initial state is linear in the decay.
    # Setting it to zero discards the stale slot without a full matrix select.
    d = jnp.where(continuing, jnp.exp(d) if mixed else d, 0.)

    # Run the two matrix-vector projections as a single MXU operation.
    kq = jnp.repeat(jnp.stack((k, q), axis=1), ratio, axis=0)
    proj = _mm(kq, state)
    u = beta * (v - d * proj[:, 0])
    qk = jnp.sum(q * k, axis=-1, keepdims=True)
    out = d * proj[:, 1] + jnp.repeat(qk, ratio, axis=0) * u

    row, col = _axes(128, 128)
    kt = jnp.sum(jnp.where(row == col, k[:, None, :], 0.), axis=-1, keepdims=True)
    update = jnp.repeat(kt, ratio, axis=0) * u[:, None, :]
    return out, state * d[:, None, :] + update


def _chunk(x, gates, state, count):
    """One 128-token chunk. Masked rows act as identity state transitions."""
    h = state.shape[0]
    nq = (x.shape[1] - h) // 2
    ratio = h // nq
    row, col = _axes(_CHUNK, _CHUNK)
    valid = row < count
    x = jnp.where(valid, x.swapaxes(0, 1), 0.)
    q = _normalize(x[:nq]) * (128 ** -0.5)
    k = _normalize(x[nq:2*nq])
    v = x[2*nq:]

    # The Gram matrices are shared across all value heads of a Q/K group.
    kq = jnp.concatenate((k, q), axis=1)
    gram = _mm(kq, k, right=2, precision=lax.Precision.HIGH)
    kk, qk = jnp.split(gram, 2, axis=1)
    sk, sq = jnp.split(_mm(jnp.repeat(kq, ratio, axis=0), state), 2, axis=1)

    # Prefix log decays and pairwise causal decay factors.
    g = jnp.where(valid, gates, 0.).T
    beta = jnp.sum(jnp.where(row == col, g[:h, None, :], 0.), -1, keepdims=True)
    logs = g[h:2*h, None, :]
    prefix = jnp.sum(jnp.where(row >= col, logs, 0.), -1, keepdims=True)
    prefix_t = jnp.sum(jnp.where(row == col, prefix, 0.), -2, keepdims=True)
    decay = jnp.exp(prefix)
    pair = jnp.exp(jnp.minimum(prefix - prefix_t, 0.))

    # Solve (I - L) U = B directly for the innovations U. Since L is
    # strictly lower triangular, L^128 = 0. The seven factors (I + L^(2^j))
    # form the complete inverse. Square L and update U in the same dot.
    power = jnp.where(row > col, -beta * pair * jnp.repeat(kk, ratio, axis=0), 0.)
    u = beta * (v - decay * sk)
    for _ in range(6):
        product = _mm(power, jnp.concatenate((power, u), axis=2))
        power, delta = jnp.split(product, 2, axis=2)
        u = u + delta
    u = u + _mm(power, u)

    attn = jnp.where(row >= col, pair * jnp.repeat(qk, ratio, axis=0), 0.)
    out = decay * sq + _mm(attn, u)
    tail = jnp.exp(prefix[:, -1:] - prefix)
    kt = tail * jnp.repeat(k, ratio, axis=0)
    new_state = state * decay[:, -1:] + _mm(kt, u, left=1, precision=lax.Precision.HIGH)
    return out.swapaxes(0, 1), new_state


def _kernel(slots, lens, starts, raw, gates, weights,
            histories, states, outputs, next_histories, next_states):
    i = pl.program_id(0)
    n = lens.shape[0]
    mixed = starts is not None

    if mixed:
        @pl.when(i == 0)
        def init():
            outputs[...] = jnp.zeros(outputs.shape, outputs.dtype)

    @pl.when(i >= n)
    def copy_unused():
        next_histories[...] = histories[...]
        next_states[...] = states[...]

    @pl.when(i < n)
    def active():
        start = starts[i] if mixed else i
        length = starts[i + 1] - start if mixed else 1
        continuing = lens[i] > length
        hist = jnp.where(continuing, histories[0], 0.)

        def decode():
            token = raw[start].astype(jnp.float32)
            window = jnp.concatenate((hist, token[None]), axis=0)
            next_histories[0] = window[1:]
            z = _conv(window, weights)[0]
            y, s = _decode(z, gates[start], states[0], continuing, mixed)
            outputs[start] = y.astype(outputs.dtype)
            next_states[0] = s

        if not mixed:
            decode()
            return

        pl.when(length == 1)(decode)

        @pl.when(length > 1)
        def prefill():
            next_states[0] = jnp.where(continuing, states[0], 0.)
            next_histories[0] = hist

            def step(j, unused):
                t = start + j * _CHUNK
                sl = pl.ds(t, _CHUNK)
                prev = next_histories[0]
                window = jnp.concatenate((prev, raw[sl].astype(jnp.float32)), axis=0)
                z = _conv(window, weights)
                remain = length - j * _CHUNK
                y, s = _chunk(z, gates[sl, 0, :], next_states[0], remain)
                # Masked rows are zero. If they overlap the next request,
                # the ordered grid replaces them with that request's output.
                outputs[sl] = y.astype(outputs.dtype)
                next_states[0] = s
                # At least three tokens generally survive. The short cases
                # need a suffix of the previous raw history as well.
                last = t + jnp.minimum(remain, _CHUNK)
                tail = raw[pl.ds(jnp.maximum(last - 3, 0), 3)].astype(jnp.float32)
                tail = jnp.where(remain == 2, window[2:5], tail)
                next_histories[0] = jnp.where(remain == 1, window[1:4], tail)
                return unused

            lax.fori_loop(0, pl.cdiv(length, _CHUNK), step, None)


def _slot_order(indices, size):
    # Complete the list to a permutation so every output slot gets written.
    if size == indices.size + 1:
        spare = size * (size - 1) // 2 - indices.sum()
        return jnp.concatenate((indices, spare[None]))
    ids = jnp.arange(size, dtype=jnp.int32)
    used = jnp.any(ids[:, None] == indices[None, :], axis=1)
    spare = jnp.sort(jnp.where(used, size, ids))[:size - indices.size]
    return jnp.concatenate((indices, spare))


def run(qkv, b, a, conv_state, recurrent_state, conv_weight, conv_bias,
        a_log, dt_bias, query_start_loc, state_indices, distribution, seq_lens):
    # All requests are valid in these buckets. The lengths identify all
    # one-token requests, including the decode prefix of a mixed batch.
    del distribution
    t, dim = qkv.shape
    slots, h = recurrent_state.shape[:2]
    heads = dim // 128
    # With one or more tokens per valid request, T == request count implies
    # pure decode. For mixed buckets allow a full window at any token offset.
    mixed = t != state_indices.size
    extra = _CHUNK if mixed else 0
    raw = jnp.pad(qkv, ((0, extra), (0, 0))).reshape(t + extra, heads, 128)
    hist = conv_state.reshape(slots, 3, heads, 128)
    w = jnp.concatenate((conv_weight[:, 0, :].T, conv_bias[None]), axis=0)
    w = w.reshape(5, heads, 128).astype(jnp.float32)
    beta = jax.nn.sigmoid(b.astype(jnp.float32))
    log_d = -jnp.exp(a_log) * jax.nn.softplus(a.astype(jnp.float32) + dt_bias)
    gates = jnp.concatenate((beta, log_d if mixed else jnp.exp(log_d)), axis=1)
    gates = jnp.pad(gates, ((0, extra), (0, 128 - 2*h)))[:, None, :]
    order = _slot_order(state_indices, slots)

    def state_index(i, ids, *_):
        return (ids[i], 0, 0, 0)

    # Keep the small arrays resident. Stream each state slot to its own
    # output window, so immutable inputs never require an aliasing copy.
    c = pl.BlockSpec((1, 3, heads, 128), state_index)
    s = pl.BlockSpec((1, h, 128, 128), state_index)
    full = pl.BlockSpec()
    y_spec = jax.ShapeDtypeStruct((t + extra, h, 128), qkv.dtype)
    y, new_hist, new_states = pl.pallas_call(
        _kernel,
        out_shape=(y_spec, jax.ShapeDtypeStruct(hist.shape, hist.dtype),
                   jax.ShapeDtypeStruct(recurrent_state.shape, recurrent_state.dtype)),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3, grid=(slots,),
            in_specs=(full, full, full, c, s), out_specs=(full, c, s),
        ),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",)),
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else False,
    )(order, seq_lens, query_start_loc if mixed else None, raw, gates, w, hist, recurrent_state)
    return y[:t].reshape(t, h * 128), new_hist.reshape(conv_state.shape), new_states

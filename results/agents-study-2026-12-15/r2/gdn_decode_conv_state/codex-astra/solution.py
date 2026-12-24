"""Gated DeltaNet with streamed, out-of-place recurrent state updates."""

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _normalize(x):
    return x * lax.rsqrt(jnp.sum(x * x, axis=-1, keepdims=True) + 1e-6)


def _bmm(a, b, left=2, right=1):
    return lax.dot_general(
        a, b, (((left,), (right,)), ((0,), (0,))), preferred_element_type=jnp.float32
    )


def _column(x):
    # Move a 128-vector from the lane to the sublane dimension. Keep
    # the reduction result replicated so it can feed an outer product.
    r = lax.broadcasted_iota(jnp.int32, (128, 128), 0)
    c = lax.broadcasted_iota(jnp.int32, (128, 128), 1)
    return jnp.sum(jnp.where(r == c, x, 0.0), axis=-1, keepdims=True)


def _unpack(row, first, count):
    return jnp.stack([row[:, h * 128 : (h + 1) * 128] for h in range(first, first + count)])


def _decode(x, beta, decay, state):
    h = state.shape[0]
    g = (x.shape[-1] // 128 - h) // 2
    repeat = h // g
    q = _normalize(_unpack(x, 0, g)) * (128**-0.5)
    k = _normalize(_unpack(x, g, g))
    v = _unpack(x, 2 * g, h)
    beta = jnp.stack([beta[:, i : i + 1] for i in range(h)])
    decay = jnp.stack([decay[:, i : i + 1] for i in range(h)])
    # Both projections consume the same state matrix.
    kq = jnp.repeat(jnp.concatenate((k, q), axis=1), repeat, axis=0)
    proj = _bmm(kq, state) * decay
    delta = beta * (v - proj[:, :1])
    qk = jnp.sum(q * k, axis=-1, keepdims=True)
    y = proj[:, 1:] + jnp.repeat(qk, repeat, axis=0) * delta
    k_col = jnp.repeat(_column(k), repeat, axis=0)
    return y[:, 0], decay * state + k_col * delta


def _conv(window, weights, bias):
    size = window.shape[0] - 3
    val = bias + window[:size] * weights[0]
    for i in range(1, 4):
        val = val + window[i : i + size] * weights[i]
    return jax.nn.silu(val)


def _prefill(q, k, v, beta, log_d, state, count):
    # Q, K, V are [heads, 128, 128]. Rows index tokens,
    # except in the state where rows index the key channel.
    h, size, _ = v.shape
    repeat = h // k.shape[0]
    r = lax.broadcasted_iota(jnp.int32, (size, size), 0)
    c = lax.broadcasted_iota(jnp.int32, (size, size), 1)
    valid = r[:, :1] < count
    q = jnp.where(valid, _normalize(q) * (128**-0.5), 0.0)
    k = jnp.where(valid, _normalize(k), 0.0)

    # Accumulate log decays locally to avoid underflow on long requests.
    acc = [log_d[:1]]
    for i in range(1, size):
        acc.append(acc[-1] + log_d[i : i + 1])
    cumulative = jnp.concatenate(acc, axis=0).reshape(size, 128)

    # Reduce a masked diagonal to broadcast each head scalar down its
    # own row. Independent lane slices cost many more TPU shuffles.
    def head_cols(mat):
        a = lax.broadcasted_iota(jnp.int32, (h, size, 128), 0)
        b = lax.broadcasted_iota(jnp.int32, (h, size, 128), 2)
        return jnp.sum(jnp.where(a == b, mat, 0.0), axis=2, keepdims=True)

    g = head_cols(cumulative)
    beta = head_cols(beta.reshape(size, 128))
    beta = jnp.where(valid, beta, 0.0)
    gt = jnp.sum(jnp.where(r == c, g, 0.0), axis=1, keepdims=True)
    decay = jnp.exp(jnp.where(r >= c, g - gt, 0.0))
    forward = jnp.exp(g)
    back = jnp.exp(g[:, -1:] - g)

    # Compute KK^T and QK^T once per group of value heads.
    kq = jnp.concatenate((k, q), axis=1)
    gram = _bmm(kq, k, right=2)
    kk, qk = jnp.split(gram, 2, axis=1)
    p = jnp.where(r > c, -beta * decay * jnp.repeat(kk, repeat, axis=0), 0.0)
    attn = jnp.where(r >= c, decay * jnp.repeat(qk, repeat, axis=0), 0.0)
    proj = _bmm(jnp.repeat(kq, repeat, axis=0), state)
    ks, qs = jnp.split(proj, 2, axis=1)

    # The vector of increments solves U = B + P U. P is strictly lower
    # triangular, so P^128 = 0. Apply (I+P)(I+P^2)...(I+P^64) to B.
    # Pair the new power and increment in a single wide MXU operation.
    u = beta * (v - forward * ks)
    for _ in range(6):
        product = _bmm(p, jnp.concatenate((p, u), axis=2))
        p, correction = jnp.split(product, 2, axis=2)
        u = u + correction
    u = u + _bmm(p, u)
    y = forward * qs + _bmm(attn, u)
    kt = jnp.repeat(k, repeat, axis=0) * back
    s = forward[:, -1:] * state + _bmm(kt, u, left=1)
    return y.swapaxes(0, 1), s


def _kernel(
    slots,
    starts,
    lengths,
    x,
    beta,
    gate,
    weights,
    bias,
    history,
    state,
    out,
    new_history,
    new_state,
    *scratch,
    chunk,
):
    i = pl.program_id(0)
    requests = lengths.shape[0]
    heads = state.shape[1]
    groups = (x.shape[-1] // 128 - heads) // 2

    if x.shape[0] != requests:

        @pl.when(i == 0)
        def initialize():
            out[...] = jnp.zeros(out.shape, out.dtype)

    @pl.when(i >= requests)
    def copy_spare():
        new_history[...] = history[...]
        new_state[...] = state[...]

    @pl.when(i < requests)
    def update():
        t = starts[i]
        n = starts[i + 1] - t
        keep = lengths[i] > n
        old = jnp.where(keep, history[0], 0.0)
        s = jnp.where(keep, state[0], 0.0)

        def token(pos, hist, prev):
            window = jnp.concatenate((hist, x[pos][None]), axis=0)
            act = _conv(window, weights[...], bias[...])[0]
            decay = jnp.exp(gate[pos]) if chunk > 1 else gate[pos]
            y, next_state = _decode(act, beta[pos], decay, prev)
            out[pos] = y.astype(out.dtype)
            new_history[0] = window[1:]
            new_state[0] = next_state

        def decode():
            token(t, old, s)

        if chunk == 1:
            decode()
            # When requests fill all token rows, all lengths must be one.
            # For small ragged buckets, advance in VMEM a token at a time.
            if x.shape[0] != requests:

                def advance(j, _):
                    token(t + j, new_history[0], new_state[0])

                lax.fori_loop(1, n, advance, None)
            return

        def prefill():
            act_ref, raw_ref = scratch
            raw_ref[:3] = old
            new_state[0] = s

            def step(j, _):
                off = j * chunk
                rows = pl.ds(t + off, chunk)
                count = jnp.minimum(n - off, chunk)
                raw_ref[3:] = x[rows]
                act_ref[...] = _conv(raw_ref[...], weights[...], bias[...])
                raw_ref[:3] = raw_ref[pl.ds(count, 3)]
                # The interpreter lacks reshape on refs. Materialize the
                # same view there, and use strided VMEM loads on TPU.
                buf = act_ref if jax.default_backend() == "tpu" else act_ref[...]
                stride = 2 * groups + heads
                flat = buf.reshape(chunk * stride, 128)

                def split(start, num):
                    return jnp.stack([flat[z::stride] for z in range(start, start + num)])

                q = split(0, groups)
                k = split(groups, groups)
                v = split(2 * groups, heads)
                log_d = jnp.where(
                    lax.broadcasted_iota(jnp.int32, (chunk, 1, 128), 0) < count,
                    gate[rows],
                    0.0,
                )
                y, next_state = _prefill(q, k, v, beta[rows], log_d, new_state[0], count)
                # Invalid rows have zero Q and hence zero output. Subsequent
                # requests overwrite any overlap in the shared output tile.
                out[rows] = y.astype(out.dtype)
                new_state[0] = next_state

            lax.fori_loop(0, (n + chunk - 1) // chunk, step, None)
            new_history[0] = raw_ref[:3]

        lax.cond(n == 1, decode, prefill)


def _stream(
    qkv,
    b,
    a,
    conv_state,
    recurrent_state,
    conv_weight,
    conv_bias,
    a_log,
    dt_bias,
    query_start_loc,
    state_indices,
    seq_lens,
    chunk,
):
    tokens, dim = qkv.shape
    num_slots, heads, dk, dv = recurrent_state.shape
    weight = conv_weight.transpose(2, 1, 0).astype(jnp.float32)
    bias = conv_bias.astype(jnp.float32).reshape(1, dim)
    beta = jax.nn.sigmoid(b.astype(jnp.float32))
    log_d = -jnp.exp(a_log) * jax.nn.softplus(
        a.astype(jnp.float32) + dt_bias.astype(jnp.float32)
    )
    gate = jnp.exp(log_d) if chunk == 1 else log_d
    pad = chunk - 1
    padded = tokens + pad
    # Compact layout makes a single raw token independently addressable.
    x = jnp.pad(qkv.astype(jnp.float32), ((0, pad), (0, 0)))[:, None]
    beta = jnp.pad(beta, ((0, pad), (0, 128 - heads)))[:, None]
    gate = jnp.pad(gate, ((0, pad), (0, 128 - heads)))[:, None]
    hist = conv_state.reshape(num_slots, 3, 1, dim)

    # Visit requests in order, then any unused slots. Completing the
    # permutation writes each tile once with no input-output alias or
    # preliminary copy. A single spare can be found with just one sum.
    if num_slots == state_indices.size + 1:
        spare = (num_slots * (num_slots - 1) // 2) - jnp.sum(state_indices)
        unused = spare[None]
    else:
        active = jnp.any(jnp.arange(num_slots)[:, None] == state_indices, axis=1)
        (unused,) = jnp.nonzero(~active, size=num_slots - state_indices.size)
    slots = jnp.concatenate((state_indices, unused))
    scratch = (
        ()
        if chunk == 1
        else (
            pltpu.VMEM((chunk, 1, dim), jnp.float32),
            pltpu.VMEM((chunk + 3, 1, dim), jnp.float32),
        )
    )
    full = pl.BlockSpec()
    hist_spec = pl.BlockSpec((1, 3, 1, dim), lambda i, m, *_: (m[i], 0, 0, 0))
    rec_spec = pl.BlockSpec((1, heads, dk, dv), lambda i, m, *_: (m[i], 0, 0, 0))
    specs = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=3,
        grid=(num_slots,),
        in_specs=(full, full, full, full, full, hist_spec, rec_spec),
        out_specs=(full, hist_spec, rec_spec),
        scratch_shapes=scratch,
    )

    def body(*args):
        _kernel(*args, chunk=chunk)

    y, hist, rec = pl.pallas_call(
        body,
        out_shape=(
            jax.ShapeDtypeStruct((padded, heads, dv), qkv.dtype),
            jax.ShapeDtypeStruct(hist.shape, hist.dtype),
            jax.ShapeDtypeStruct(recurrent_state.shape, recurrent_state.dtype),
        ),
        grid_spec=specs,
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",)),
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else False,
        name="gdn_stream",
    )(slots, query_start_loc, seq_lens, x, beta, gate, weight, bias, hist, recurrent_state)
    return y[:tokens].reshape(tokens, -1), hist.reshape(conv_state.shape), rec


def run(
    qkv,
    b,
    a,
    conv_state,
    recurrent_state,
    conv_weight,
    conv_bias,
    a_log,
    dt_bias,
    query_start_loc,
    state_indices,
    distribution,
    seq_lens,
):
    # Every request is valid in this contract. The offsets alone identify
    # the one-token requests, including those in mixed batches.
    # Avoid the matrix solve if even the longest request would be short.
    return _stream(
        qkv,
        b,
        a,
        conv_state,
        recurrent_state,
        conv_weight,
        conv_bias,
        a_log,
        dt_bias,
        query_start_loc,
        state_indices,
        seq_lens,
        128 if qkv.shape[0] - state_indices.size >= 32 else 1,
    )

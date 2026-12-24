"""Chunked gated DeltaNet for head dimension 128."""

import jax
from jax import lax
import jax.numpy as jnp


def _mm(a, b):
    return jnp.matmul(a, b, precision=lax.Precision.HIGHEST)


def _solve(x, p):
    """Return x @ inv(I - p), for strictly upper triangular p.

    After r rounds, x includes terms of degrees 0 through 2**r - 1
    and p is the 2**r power. Multiplication on the right lets both
    updates share the same right operand in a single batched dot.
    """
    n = p.shape[-1]
    for _ in range((n - 1).bit_length() - 1):
        pair = _mm(jnp.concatenate((p, x), axis=-2), p)
        p = pair[..., :n, :]
        x = x + pair[..., n:, :]
    return x + _mm(x, p)


def run(q, k, v, beta, g, initial_state):
    batch, tokens, heads, d = q.shape
    group = v.shape[2] // heads
    width = min(128, tokens)
    count = tokens // width
    nh = batch * heads

    # Scan by chunk. Each batch/key head owns 'group' consecutive
    # value heads. Keep the time dimension minor for the gates.
    def vectors(a):
        a = a.reshape(batch, count, width, -1, d)
        return a.transpose(1, 0, 3, 2, 4).reshape(count, -1, width, d)

    def gates(a):
        a = a.reshape(batch, count, width, heads, group)
        return a.transpose(1, 0, 3, 4, 2).reshape(count, nh, group, width)

    log_decay = jnp.cumsum(gates(g), axis=-1)
    positions = jnp.arange(width)
    causal = positions[:, None] <= positions[None, :]
    strict = positions[:, None] < positions[None, :]

    def step(state, inputs):
        kt, qt, vt, b, log_d = inputs
        kq = jnp.concatenate((kt, qt), axis=1).astype(jnp.float32)
        kq *= lax.rsqrt(jnp.sum(kq * kq, axis=-1, keepdims=True) + 1e-6)
        key = kq[:, :width, :]

        # State is [nh, group, value, key]. The shared product computes
        # K K^T, K Q^T, S^T K^T and S^T Q^T together (512 x 256).
        left = jnp.concatenate((key, state.reshape(nh, group * d, d)), axis=1)
        dots = _mm(left, kq.swapaxes(-1, -2))
        gram = dots[:, None, :width, :]
        reads = dots[:, width:, :].reshape(nh, group, d, 2 * width)

        # Row i contributes to column j with the decay from i+1 through j.
        log_d = log_d[:, :, None, :]
        decay = jnp.exp(log_d)
        diff = log_d - log_d.swapaxes(-1, -2)
        relative = jnp.exp(jnp.where(causal, diff, -jnp.inf))
        b = b[:, :, None, :]

        # Delta^T = rhs + Delta^T @ p. Exclude self for prediction,
        # then include self when reading the updated state.
        values = vt.reshape(nh, group, width, d).swapaxes(-1, -2)
        rhs = (values - reads[..., :width] * decay) * b
        p = jnp.where(strict, -gram[..., :width] * relative * b, 0.0)
        delta = _solve(rhs, p)
        out = reads[..., width:] * decay + _mm(delta, gram[..., width:] * relative)
        out = (out * (d ** -0.5)).astype(jnp.bfloat16)

        tail = jnp.exp(log_d[..., -1:] - log_d)
        updates = (delta * tail).reshape(nh, group * d, width)
        state = state * decay[..., -1:] + _mm(updates, key).reshape(state.shape)
        return state, out

    state = initial_state.reshape(nh, group, d, d).swapaxes(-1, -2)
    xs = (vectors(k), vectors(q), vectors(v), gates(beta), log_decay)
    state, out = lax.scan(step, state, xs)
    out = out.reshape(count, batch, heads * group, d, width)
    out = out.transpose(1, 0, 4, 2, 3).reshape(v.shape)
    return out, state.swapaxes(-1, -2).reshape(initial_state.shape)

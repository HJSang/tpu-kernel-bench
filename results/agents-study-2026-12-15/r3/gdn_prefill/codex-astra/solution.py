"""Chunked float32 Gated DeltaNet for three value heads per key head."""

import jax
import jax.numpy as jnp
from jax import lax


CHUNK = 128
GROUP = 3


def _mm(x, y):
    return jnp.matmul(x, y, precision=lax.Precision.HIGHEST)


def _solve(power, delta):
    """Solve D = delta + power @ D for strictly lower triangular power."""
    # At distance m, power = L**m and delta contains terms 0 through m-1
    # of the geometric sum applied to the original right-hand side. Compute
    # L**(2m) and the next m terms with a single 128 x 256 result per head.
    for _ in range(6):
        pair = _mm(power, jnp.concatenate((power, delta), axis=-1))
        power = pair[..., :CHUNK]
        delta = delta + pair[..., CHUNK:]
    # L**128 vanishes exactly by triangularity.
    return delta + _mm(power, delta)


def _step(state, xs):
    kq, scores, v, beta, prefix = xs
    k = kq[..., :CHUNK, :]
    # Keep the group axis implicit on the left so the three 128-column
    # right operands can share one matrix multiplication.
    from_state = _mm(kq[..., None, :, :], state)
    prediction, read = jnp.split(from_state, 2, axis=-2)
    kk, qk = jnp.split(scores[..., None, :, :], 2, axis=-2)

    # Decay from just after token j through token i. Mask before exp to
    # avoid ever exponentiating a large positive difference.
    i = jnp.arange(CHUNK)
    log_decay = prefix[..., :, None] - prefix[..., None, :]
    decay = jnp.exp(jnp.where(i[:, None] >= i[None, :], log_decay, -jnp.inf))
    carry = jnp.exp(prefix)[..., None]
    beta = beta[..., None]

    # Prediction sees only earlier deltas. The read also sees the diagonal.
    lower = jnp.where(i[:, None] > i[None, :], -beta * decay * kk, 0.0)
    rhs = beta * (v.astype(jnp.float32) - carry * prediction)
    delta = _solve(lower, rhs)
    out = carry * read + _mm(decay * qk, delta)

    tail = jnp.exp(prefix[..., -1:] - prefix)[..., None]
    update = _mm(jnp.swapaxes(k, -1, -2)[..., None, :, :], tail * delta)
    state = carry[..., -1:, :] * state + update
    return state, out.astype(jnp.bfloat16)


def run(q, k, v, beta, g, initial_state):
    batch, tokens, heads, dim = k.shape
    chunks = (tokens + CHUNK - 1) // CHUNK

    def blocked(x, groups):
        # A zero beta and a zero log decay make padding an identity step.
        if tokens % CHUNK:
            x = lax.pad(x, jnp.zeros((), x.dtype),
                        [(0, 0, 0), (0, chunks * CHUNK - tokens, 0)]
                        + [(0, 0, 0)] * (x.ndim - 2))
        shape = (batch, chunks, CHUNK, heads) + groups + x.shape[3:]
        x = x.reshape(shape)
        return jnp.moveaxis(jnp.swapaxes(x, 0, 1), 2, 3 + len(groups))

    def normalize(x):
        x = blocked(x, ()).astype(jnp.float32)
        return x * lax.rsqrt(jnp.sum(x * x, axis=-1, keepdims=True) + 1e-6)

    k = normalize(k)
    q = normalize(q) * (dim ** -0.5)
    kq = jnp.concatenate((k, q), axis=-2)
    # Both Gram matrices are shared by the three consecutive value heads.
    scores = _mm(kq, jnp.swapaxes(k, -1, -2))
    values = blocked(v, (GROUP,))
    gates = blocked(beta, (GROUP,))
    prefix = jnp.cumsum(blocked(g, (GROUP,)), axis=-1)
    state = initial_state.reshape(batch, heads, GROUP, dim, dim)
    state, out = lax.scan(_step, state, (kq, scores, values, gates, prefix))
    out = out.transpose(1, 0, 4, 2, 3, 5).reshape(
        batch, chunks * CHUNK, heads * GROUP, dim)
    return out[:, :tokens], state.reshape(initial_state.shape)

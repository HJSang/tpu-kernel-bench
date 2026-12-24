"""Chunked Gated DeltaNet with a finite matrix series for the token updates."""

import jax
import jax.numpy as jnp
from jax import lax


def _mm(x, y):
    return jnp.matmul(x, y, precision=lax.Precision.HIGHEST)


def _normalize(x):
    x = x.astype(jnp.float32)
    return x * lax.rsqrt(jnp.sum(x * x, axis=-1, keepdims=True) + 1e-6)


def _step(state, inputs):
    # state is [batch * key_heads, group, value_dim, key_dim]. With this
    # orientation, all three heads can multiply the same RHS in one dot.
    q, k, v, beta, log_prefix = inputs
    size = k.shape[-2]
    pos = jnp.arange(size)
    past = pos[:, None] > pos[None, :]
    log_ratio = log_prefix[..., :, None] - log_prefix[..., None, :]
    decay = jnp.exp(jnp.where(pos[:, None] >= pos[None, :], log_ratio, -jnp.inf))
    carry = jnp.exp(log_prefix)[..., None, :]
    beta = beta[..., None, :]

    # For token i the state entering its prediction contains the incoming
    # chunk state scaled by carry[i], plus all earlier updates j scaled by
    # decay[i,j]. Hence delta = rhs + L @ delta in token-major notation.
    gram = _mm(k, k.mT)
    lower = jnp.where(past, gram * decay, 0.0)
    power = -beta.mT * lower
    delta = beta * (v.mT.astype(jnp.float32) - carry * _mm(state, k.mT))

    # L**size = 0, so (I-L)^-1 = (I+L)(I+L^2)...(I+L^(size/2)).
    # Apply each factor directly to the value-major RHS.
    for i in range(size.bit_length() - 1):
        delta = delta + _mm(delta, power.mT)
        if (2 << i) < size:
            power = _mm(power, power)

    # Include the diagonal for reads. The last row of decay also gives
    # the weights of the updates in the outgoing state.
    attention = _mm(q, k.mT) * decay
    output = carry * _mm(state, q.mT) + _mm(delta, attention.mT)
    state = carry[..., -1:] * state + _mm(delta * decay[..., -1:, :], k)
    return state, output.mT.astype(jnp.bfloat16)


def _prefill(q, k, v, beta, g, initial_state, size):
    batch, tokens, heads, width = k.shape
    group = v.shape[2] // heads
    chunks = (tokens + size - 1) // size
    pad = chunks * size - tokens

    def blocked(x, groups):
        # Zero beta and log decay make padded tokens identity transitions.
        if pad:
            x = jnp.pad(x, ((0, 0), (0, pad)) + ((0, 0),) * (x.ndim - 2))
        tail = x.shape[3:]
        x = x.reshape(batch, chunks, size, heads, groups, *tail)
        x = jnp.moveaxis(x, (1, 2), (0, 4))
        return x.reshape(chunks, batch * heads, groups, size, *tail)

    q = _normalize(blocked(q, 1)) / jnp.sqrt(jnp.float32(width))
    k = _normalize(blocked(k, 1))
    v = blocked(v, group)
    beta = blocked(beta, group)
    log_prefix = jnp.cumsum(blocked(g, group), axis=-1)
    state = initial_state.reshape(batch * heads, group, width, width).mT
    state, out = lax.scan(_step, state, (q, k, v, beta, log_prefix))

    out = out.reshape(chunks, batch, heads * group, size, width)
    out = out.transpose(1, 0, 3, 2, 4).reshape(batch, chunks * size, heads * group, width)
    return out[:, :tokens], state.mT.reshape(initial_state.shape)


def run(q, k, v, beta, g, initial_state):
    return _prefill(q, k, v, beta, g, initial_state, size=128)

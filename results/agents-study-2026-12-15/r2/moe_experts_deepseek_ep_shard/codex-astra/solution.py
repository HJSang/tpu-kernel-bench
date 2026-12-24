"""Batch expert projections and combine routed rows in local expert order."""

import jax
import jax.numpy as jnp
from jax import lax


def _linear(x, w):
    return jnp.matmul(x, w, preferred_element_type=jnp.float32).astype(jnp.bfloat16)


def _mlp(x, gate, up, down):
    g = _linear(x, gate)
    u = _linear(x, up)
    s = jax.nn.silu(g.astype(jnp.float32)).astype(jnp.bfloat16)
    return _linear(s * u, down)


def _combine(y, scales, positions, slots):
    # positions[e, t] indexes the flattened output, or is -1 for a miss.
    # All row numbers for e precede those for e+1. There are at most
    # 'slots' hits per token, so top_k gives all hits in reverse order.
    weighted = (y.astype(jnp.float32) * scales[..., None]).astype(jnp.bfloat16)
    flat = weighted.reshape(-1, y.shape[-1])
    indices = lax.top_k(positions.T, slots)[0].T
    total = jnp.zeros((positions.shape[1], y.shape[-1]), dtype=y.dtype)
    for i in range(slots - 1, -1, -1):
        idx = indices[i]
        contribution = flat[jnp.maximum(idx, 0)]
        total = total + jnp.where(idx[:, None] >= 0, contribution, 0)
    return total


def run(x, local_ids, weights, w_gate, w_up, w_down,
        w_shared_gate, w_shared_up, w_shared_down):
    tokens, slots = local_ids.shape
    experts = w_gate.shape[0]
    expert = jnp.arange(experts)[:, None]
    token = jnp.arange(tokens)
    # Unique local ids imply one weight per (expert, token) at most.
    match = local_ids.T[:, None, :] == expert[None, :, :]
    hits = jnp.any(match, axis=0)
    scales = jnp.sum(jnp.where(match, weights.T[:, None, :], 0), axis=0)

    if tokens <= 64:
        # The whole batch fits in a small MXU tile. Reuse each expert's
        # weights across the batch without packing inputs.
        inputs = jnp.broadcast_to(x, (experts, *x.shape))
        y = _mlp(inputs, w_gate, w_up, w_down)
        positions = jnp.where(hits, expert * tokens + token, -1)
        routed = _combine(y, scales, positions, slots)
    else:
        capacity = min(tokens, 256)

        def step(state):
            first, result = state
            pending = hits & (token >= first)
            rank = jnp.cumsum(pending, axis=1, dtype=jnp.int32)
            # End this pass just before the first expert overflows. All
            # tokens below 'end' can be finalized, in any load distribution.
            end = jnp.sum(jnp.all(rank <= capacity, axis=0), dtype=jnp.int32)
            # Descending priority gives the same order as the prefix ranks.
            priority = jnp.where(pending, tokens - token, 0)
            rows = lax.top_k(priority, capacity)[1]
            y = _mlp(x[rows], w_gate, w_up, w_down)
            selected = jnp.take_along_axis(scales, rows, axis=1)
            active = pending & (token < end)
            positions = jnp.where(active, expert * capacity + rank - 1, -1)
            partial = _combine(y, selected, positions, slots)
            return end, jnp.where((token >= first)[:, None], partial, result)

        _, routed = lax.while_loop(lambda state: state[0] < tokens, step,
                                  (jnp.int32(0), jnp.zeros_like(x)))

    shared = _mlp(x, w_shared_gate, w_shared_up, w_shared_down)
    return routed + shared

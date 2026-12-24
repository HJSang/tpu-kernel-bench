"""DeepSeek EP8 shard with batched expert projections."""

import jax
from jax import lax
import jax.numpy as jnp


def _linear(x, w):
    # A rank-3 input has one independent matmul per expert.
    return jnp.matmul(x, w, preferred_element_type=jnp.float32).astype(jnp.bfloat16)


def _mlp(x, gate, up, down):
    g = _linear(x, gate)
    u = _linear(x, up)
    s = jax.nn.silu(g.astype(jnp.float32)).astype(jnp.bfloat16)
    return _linear(s * u, down)


def _combine(rows):
    # Keep a left fold. A tree reduction would move the bf16 roundings.
    result = rows[0]
    for i in range(1, rows.shape[0]):
        result = result + rows[i]
    return result


def _decode(x, hit, scale, gate, up, down):
    # Even the full decode batch fits in one MXU row tile. Masking the
    # inputs gives the dots an explicit expert batch dimension.
    inputs = jnp.where(hit[:, :, None], x[None, :, :], 0)
    y = _mlp(inputs, gate, up, down)
    return _combine((y.astype(jnp.float32) * scale[:, :, None]).astype(x.dtype))


def _prefill(x, hit, scale, gate, up, down, capacity=256):
    experts, tokens = hit.shape
    token = jnp.arange(tokens)
    expert = jnp.arange(experts)[:, None]
    sentinel = experts * capacity

    def process(state):
        start, previous = state
        active = hit & (token >= start)

        # Pack the first 'capacity' remaining tokens of each expert.
        # All positive keys are unique and larger for earlier tokens.
        keys, rows = lax.top_k(jnp.where(active, tokens - token, 0), capacity)
        # Finish only a prefix for which every route is present. If an
        # expert fills its tile, continue after its last included token.
        end = jnp.min(jnp.where(keys[:, -1] > 0, rows[:, -1] + 1, tokens))

        packed = x[rows]
        y = _mlp(packed, gate, up, down)
        coeff = jnp.take_along_axis(scale, rows, axis=1)
        y = (y.astype(jnp.float32) * coeff[:, :, None]).astype(x.dtype)

        # Invert the packing. Within an expert the row is its prefix
        # count minus one. Sorting flat addresses puts experts in order.
        rank = jnp.cumsum(active, axis=1, dtype=jnp.int32) - 1
        address = expert * capacity + rank
        address = jnp.where(active & (token < end), address, sentinel)
        ordered = jnp.sort(address, axis=0)[:8]
        table = jnp.pad(y.reshape(sentinel, -1), ((0, 1), (0, 0)))
        routed = _combine(table[ordered])
        return end, jnp.where((token < start)[:, None], previous, routed)

    return lax.while_loop(lambda state: state[0] < tokens, process,
                          (jnp.int32(0), jnp.zeros_like(x)))[1]


def run(x, local_ids, weights, w_gate, w_up, w_down,
        w_shared_gate, w_shared_up, w_shared_down):
    experts = jnp.arange(w_gate.shape[0])
    # [slot, expert, token]. At most one slot matches each (expert, token).
    match = local_ids.T[:, None, :] == experts[None, :, None]
    hit = jnp.any(match, axis=0)
    scale = jnp.sum(jnp.where(match, weights.T[:, None, :], 0.0), axis=0)

    route = _decode if x.shape[0] <= 256 else _prefill
    routed = route(x, hit, scale, w_gate, w_up, w_down)
    shared = _mlp(x, w_shared_gate, w_shared_up, w_shared_down)
    return routed + shared

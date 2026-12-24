"""Batched decode and expert-sorted, tiled prefill for a DeepSeek EP shard."""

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


def _weighted(y, weight):
    return (y.astype(jnp.float32) * weight[..., None]).astype(jnp.bfloat16)


def _decode(x, ids, weights, gate, up, down):
    # The entire decode batch fits in one row tile. Keep the expert axis
    # as a matmul batch dimension, streaming each stack of matrices once.
    experts = gate.shape[0]
    selected = ids[None, :, :] == jnp.arange(experts)[:, None, None]
    # At most one weight per (expert, token) is selected.
    scale = jnp.where(selected, weights[None, :, :], 0.0).sum(axis=-1)
    inputs = jnp.broadcast_to(x, (experts,) + x.shape)
    ys = _mlp(inputs, gate, up, down)
    contributions = _weighted(ys, scale)

    # An ordinary sum might change the bf16 reduction order.
    routed = contributions[0]
    for expert in range(1, experts):
        routed = routed + contributions[expert]
    return routed


def _prefill(x, ids, weights, gate, up, down):
    tile = 256
    tokens, slots = ids.shape
    experts = gate.shape[0]

    # Pack the expert and the original (token, slot) position into a
    # single sortable integer. Remote routes sort past all local routes.
    flat_ids = ids.reshape(-1)
    size = flat_ids.size
    local = flat_ids >= 0
    count = local.sum()
    keys = jnp.where(local, flat_ids, experts) * size + jnp.arange(size)
    keys = lax.sort(keys, is_stable=False)
    # Even an all-local assignment can take a full slice at the last row.
    keys = jnp.pad(keys, (0, tile), constant_values=experts * size)
    flat_weights = weights.reshape(-1)

    def process(state):
        pos, routed = state
        block = lax.dynamic_slice_in_dim(keys, pos, tile)
        expert = block[0] // size
        valid = block // size == expert
        offsets = block % size
        rows = offsets // slots
        y = _mlp(x[rows], gate[expert], up[expert], down[expert])
        contribution = _weighted(y, flat_weights[offsets])

        # For one expert the token indices are sorted and unique. Send
        # the tail to distinct out-of-bounds indices and skip those writes.
        dest = jnp.where(valid, rows, tokens + jnp.arange(tile))
        routed = routed.at[dest].add(contribution, mode="drop",
                                     indices_are_sorted=True, unique_indices=True)
        # Advance only over this expert, continuing it if it fills the tile.
        return pos + valid.sum(), routed

    _, routed = lax.while_loop(lambda state: state[0] < count, process,
                               (jnp.int32(0), jnp.zeros_like(x)))
    return routed


def run(x, local_ids, weights, w_gate, w_up, w_down,
        w_shared_gate, w_shared_up, w_shared_down):
    route = _decode if x.shape[0] <= 64 else _prefill
    routed = route(x, local_ids, weights, w_gate, w_up, w_down)
    shared = _mlp(x, w_shared_gate, w_shared_up, w_shared_down)
    return routed + shared

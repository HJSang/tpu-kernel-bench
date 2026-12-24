"""GPT-OSS MoE with expert-major packed routes for grouped matmuls."""

import jax
from jax import lax
import jax.numpy as jnp


def linear(x, w, b):
    return (jnp.dot(x, w, preferred_element_type=jnp.float32)
            + b.astype(jnp.float32)).astype(jnp.bfloat16)


def decode(x, ids, weights, w_gate_up, b_gate_up, w_down, b_down):
    # Keep the dense baseline for batch 64. Even the whole batch fits in
    # one MXU row tile, and these matmuls primarily stream the weights.
    out = jnp.zeros_like(x)
    for expert in range(w_gate_up.shape[0]):
        gate_up = linear(x, w_gate_up[expert], b_gate_up[expert])
        gate, up = gate_up[..., ::2], gate_up[..., 1::2]
        gate = jnp.minimum(gate, 7.0)
        up = jnp.clip(up, -7.0, 7.0)
        gated = ((up + 1) * gate * jax.nn.sigmoid(1.702 * gate)).astype(jnp.bfloat16)
        expert_out = linear(gated, w_down[expert], b_down[expert])
        selected = jnp.where(ids == expert, weights, jnp.zeros_like(weights))
        weight = jnp.sum(selected, axis=1)
        weighted = (expert_out * weight[:, None]).astype(jnp.bfloat16)
        out = (out + weighted).astype(jnp.bfloat16)
    return out


def pack_routes(ids, num_experts):
    # Sort one integer per route. The low part identifies its original
    # token and softmax slot, even when the same expert serves many tokens.
    routes = ids.size
    rows = jnp.arange(routes, dtype=jnp.int32)
    flat_ids = ids.reshape(-1)
    sizes = jax.nn.one_hot(flat_ids, num_experts, dtype=jnp.int32).sum(axis=0)
    packed = lax.sort(flat_ids * routes + rows, is_stable=False)
    experts, slots = packed // routes, packed % routes
    tokens = slots // ids.shape[1]

    # Within each token, increasing packed row is increasing expert ID.
    # This second sort gives four addresses in the required addition order.
    positions = lax.sort(tokens * routes + rows, is_stable=False) % routes
    return sizes, experts, slots, tokens, positions.reshape(ids.shape)


def grouped_linear(x, w, b, sizes, experts):
    acc = lax.ragged_dot(x, w, sizes, preferred_element_type=jnp.float32,
                         out_sharding=jax.typeof(x).sharding)
    bias = b.at[experts].get(indices_are_sorted=True, wrap_negative_indices=False)
    return (acc + bias.astype(jnp.float32)).astype(jnp.bfloat16)


def grouped(x, ids, weights, w_gate_up, b_gate_up, w_down, b_down):
    sizes, experts, slots, tokens, positions = pack_routes(ids, w_gate_up.shape[0])
    packed_x = x.at[tokens].get(wrap_negative_indices=False)
    gu = grouped_linear(packed_x, w_gate_up, b_gate_up, sizes, experts)
    gate = jnp.minimum(gu[:, ::2], 7.0)
    up = jnp.clip(gu[:, 1::2], -7.0, 7.0)
    # Round the scaled gate, sigmoid and products separately as in the oracle.
    scaled = (1.702 * gate.astype(jnp.float32)).astype(jnp.bfloat16)
    sigmoid = jax.nn.sigmoid(scaled.astype(jnp.float32)).astype(jnp.bfloat16)
    gated = (up + 1) * (gate * sigmoid)
    y = grouped_linear(gated, w_down, b_down, sizes, experts)
    packed_weights = weights.reshape(-1).at[slots].get(wrap_negative_indices=False)
    weighted = y * packed_weights[:, None]

    out = weighted.at[positions[:, 0]].get(wrap_negative_indices=False)
    for i in range(1, ids.shape[1]):
        out = out + weighted.at[positions[:, i]].get(wrap_negative_indices=False)
    return out


def run(x, w_router, b_router, w_gate_up, b_gate_up, w_down, b_down):
    logits = linear(x, w_router, b_router)
    top, ids = lax.top_k(logits, 4)
    weights = jax.nn.softmax(top.astype(jnp.float32), axis=-1).astype(jnp.bfloat16)
    apply_experts = decode if x.shape[0] == 64 else grouped
    return apply_experts(x, ids, weights, w_gate_up, b_gate_up, w_down, b_down)

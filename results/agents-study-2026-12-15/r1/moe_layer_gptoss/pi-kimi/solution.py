"""Routed GPT-OSS MoE using TPU grouped matrix multiplies."""
import jax
import jax.numpy as jnp

ALPHA = 1.702
LIMIT = 7.0


def linear(x, w, b):
    return (jnp.dot(x, w, preferred_element_type=jnp.float32)
            + b.astype(jnp.float32)).astype(jnp.bfloat16)


def dense(x, w_gate_up, b_gate_up, w_down, b_down, ids, weights):
    out = jnp.zeros_like(x)
    for expert in range(w_gate_up.shape[0]):
        gate_up = linear(x, w_gate_up[expert], b_gate_up[expert])
        gate = jnp.minimum(gate_up[:, ::2], LIMIT)
        up = jnp.clip(gate_up[:, 1::2], -LIMIT, LIMIT)
        gated = ((up + 1) * gate * jax.nn.sigmoid(ALPHA * gate)).astype(jnp.bfloat16)
        expert_out = linear(gated, w_down[expert], b_down[expert])
        selected = jnp.where(ids == expert, weights, jnp.zeros_like(weights))
        weight = jnp.sum(selected, axis=1)
        weighted = (expert_out * weight[:, None]).astype(jnp.bfloat16)
        out = (out + weighted).astype(jnp.bfloat16)
    return out


def run(x, w_router, b_router, w_gate_up, b_gate_up, w_down, b_down):
    tokens = x.shape[0]
    logits = linear(x, w_router, b_router)
    top, ids = jax.lax.top_k(logits, 4)
    weights = jax.nn.softmax(top.astype(jnp.float32), axis=-1).astype(jnp.bfloat16)
    if tokens <= 64:
        return dense(x, w_gate_up, b_gate_up, w_down, b_down, ids, weights)

    flat_ids = ids.reshape(-1)
    order = jnp.argsort(flat_ids, stable=True)
    experts = flat_ids[order]
    token_ids = jnp.broadcast_to(jnp.arange(tokens, dtype=jnp.int32)[:, None], ids.shape).reshape(-1)[order]
    group_sizes = jnp.bincount(flat_ids, length=w_gate_up.shape[0])

    routed_x = x[token_ids]
    gate_up = jax.lax.ragged_dot(
        routed_x, w_gate_up, group_sizes, preferred_element_type=jnp.float32,
        out_sharding=jax.sharding.NamedSharding(
            jax.sharding.get_abstract_mesh(), jax.sharding.PartitionSpec()))
    gate_up = (gate_up + b_gate_up[experts].astype(jnp.float32)).astype(jnp.bfloat16)
    gate = jnp.minimum(gate_up[:, ::2], LIMIT)
    up = jnp.clip(gate_up[:, 1::2], -LIMIT, LIMIT)
    gated = ((up + 1) * gate * jax.nn.sigmoid(ALPHA * gate)).astype(jnp.bfloat16)

    routed_y = jax.lax.ragged_dot(
        gated, w_down, group_sizes, preferred_element_type=jnp.float32,
        out_sharding=jax.sharding.NamedSharding(
            jax.sharding.get_abstract_mesh(), jax.sharding.PartitionSpec()))
    routed_y = (routed_y + b_down[experts].astype(jnp.float32)).astype(jnp.bfloat16)
    weighted = (routed_y * weights.reshape(-1)[order, None]).astype(jnp.bfloat16)
    return jnp.zeros_like(x).at[token_ids].add(weighted)

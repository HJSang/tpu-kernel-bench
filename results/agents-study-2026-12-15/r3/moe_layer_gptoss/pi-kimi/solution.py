"""Sparse routed gpt-oss MoE using TPU ragged matrix multiplication."""
import jax
import jax.numpy as jnp


def _linear(x, w, b):
    return (jnp.dot(x, w, preferred_element_type=jnp.float32)
            + b.astype(jnp.float32)).astype(jnp.bfloat16)


def _ragged_dot(x, w, group_sizes):
    sharding = jax.sharding.PartitionSpec() if jax.default_backend() == "tpu" else None
    return jax.lax.ragged_dot(
        x, w, group_sizes, preferred_element_type=jnp.float32,
        out_sharding=sharding)


def _dense(x, w_router, b_router, w_gate_up, b_gate_up, w_down, b_down):
    logits = _linear(x, w_router, b_router)
    top, ids = jax.lax.top_k(logits, 4)
    weights = jax.nn.softmax(top.astype(jnp.float32), axis=-1).astype(jnp.bfloat16)
    out = jnp.zeros_like(x)
    for expert in range(w_gate_up.shape[0]):
        gate_up = _linear(x, w_gate_up[expert], b_gate_up[expert])
        gate = jnp.minimum(gate_up[..., ::2], 7.0)
        up = jnp.clip(gate_up[..., 1::2], -7.0, 7.0)
        gated = ((up + 1) * gate * jax.nn.sigmoid(1.702 * gate)).astype(jnp.bfloat16)
        expert_out = _linear(gated, w_down[expert], b_down[expert])
        selected = jnp.where(ids == expert, weights, jnp.zeros_like(weights))
        weight = jnp.sum(selected, axis=1)
        weighted = (expert_out * weight[:, None]).astype(jnp.bfloat16)
        out = (out + weighted).astype(jnp.bfloat16)
    return out


def run(x, w_router, b_router, w_gate_up, b_gate_up, w_down, b_down):
    if x.shape[0] == 64:
        return _dense(x, w_router, b_router, w_gate_up, b_gate_up, w_down, b_down)
    logits = _linear(x, w_router, b_router)
    top, ids = jax.lax.top_k(logits, 4)
    weights = jax.nn.softmax(top.astype(jnp.float32), axis=-1).astype(jnp.bfloat16)

    flat_experts = ids.reshape(-1)
    order = jnp.argsort(flat_experts, stable=True)
    experts = flat_experts[order]
    tokens = (jnp.arange(flat_experts.size, dtype=jnp.int32) // 4)[order]
    route_weights = weights.reshape(-1)[order]
    group_sizes = jnp.bincount(flat_experts, length=w_gate_up.shape[0]).astype(jnp.int32)
    sorted_x = x[tokens]

    gate_up = _ragged_dot(sorted_x, w_gate_up, group_sizes)
    gate_up = (gate_up + b_gate_up[experts].astype(jnp.float32)).astype(jnp.bfloat16)
    gate = jnp.minimum(gate_up[..., ::2], 7.0)
    up = jnp.clip(gate_up[..., 1::2], -7.0, 7.0)
    gated = ((up + 1) * gate * jax.nn.sigmoid(1.702 * gate)).astype(jnp.bfloat16)

    expert_out = _ragged_dot(gated, w_down, group_sizes)
    expert_out = (expert_out + b_down[experts].astype(jnp.float32)).astype(jnp.bfloat16)
    weighted = (expert_out * route_weights[:, None]).astype(jnp.bfloat16)
    return jnp.zeros_like(x).at[tokens].add(weighted)

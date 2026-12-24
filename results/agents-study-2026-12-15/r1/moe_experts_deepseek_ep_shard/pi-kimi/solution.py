import jax
import jax.numpy as jnp


def _mm(a, w):
    return jnp.dot(a, w, preferred_element_type=jnp.float32).astype(jnp.bfloat16)


def _mlp(x, w_gate, w_up, w_down):
    gate = _mm(x, w_gate)
    up = _mm(x, w_up)
    hidden = (jax.nn.silu(gate) * up).astype(jnp.bfloat16)
    return _mm(hidden, w_down)


def _ragged_mm(a, w, group_sizes):
    out_sharding = (jax.sharding.PartitionSpec()
                    if jax.get_abstract_mesh().size else None)
    return jax.lax.ragged_dot(
        a, w, group_sizes, preferred_element_type=jnp.float32,
        out_sharding=out_sharding
    ).astype(jnp.bfloat16)


def _dense_small(x, local_ids, weights, w_gate, w_up, w_down):
    batched_x = jnp.broadcast_to(x, (w_gate.shape[0],) + x.shape)
    gate = jnp.matmul(batched_x, w_gate,
                      preferred_element_type=jnp.float32).astype(jnp.bfloat16)
    up = jnp.matmul(batched_x, w_up,
                    preferred_element_type=jnp.float32).astype(jnp.bfloat16)
    hidden = (jax.nn.silu(gate) * up).astype(jnp.bfloat16)
    y = jnp.matmul(hidden, w_down,
                   preferred_element_type=jnp.float32).astype(jnp.bfloat16)
    route_weights = jax.nn.one_hot(local_ids, w_gate.shape[0], dtype=jnp.float32)
    route_weights = jnp.sum(route_weights * weights[..., None], axis=1)
    contribution = (y.astype(jnp.float32) * route_weights.T[:, :, None]).astype(jnp.bfloat16)
    return jnp.sum(contribution, axis=0, dtype=jnp.float32).astype(jnp.bfloat16)


def run(x, local_ids, weights, w_gate, w_up, w_down,
        w_shared_gate, w_shared_up, w_shared_down):
    tokens = x.shape[0]
    experts = w_gate.shape[0]
    if tokens <= 64:
        routed = _dense_small(x, local_ids, weights, w_gate, w_up, w_down)
        shared = _mlp(x, w_shared_gate, w_shared_up, w_shared_down)
        return (routed + shared).astype(jnp.bfloat16)
    ids = local_ids.reshape(-1)
    route_weights = weights.reshape(-1)
    valid = ids >= 0
    keys = jnp.where(valid, ids, experts)
    order = jnp.argsort(keys)
    sorted_ids = ids[order]
    sorted_valid = sorted_ids >= 0
    rows = order // local_ids.shape[1]
    group_sizes = jnp.bincount(keys, length=experts + 1)[:experts]

    gathered = x[rows]
    gate = _ragged_mm(gathered, w_gate, group_sizes)
    up = _ragged_mm(gathered, w_up, group_sizes)
    hidden = (jax.nn.silu(gate) * up).astype(jnp.bfloat16)
    y = _ragged_mm(hidden, w_down, group_sizes)
    contribution = (y.astype(jnp.float32) * route_weights[order, None]).astype(jnp.bfloat16)
    contribution = jnp.where(sorted_valid[:, None], contribution, jnp.bfloat16(0))
    routed = jnp.zeros_like(x).at[rows].add(contribution)
    shared = _mlp(x, w_shared_gate, w_shared_up, w_shared_down)
    return (routed + shared).astype(jnp.bfloat16)

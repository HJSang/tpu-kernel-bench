import jax
import jax.numpy as jnp

F32 = jnp.float32
BF16 = jnp.bfloat16


def run(x, topk_ids, topk_weights, w_gate_up, w_down):
    tokens, hidden_size = x.shape
    top_k = topk_ids.shape[1]
    experts = w_gate_up.shape[0]
    sharding = jax.sharding.NamedSharding(
        jax.get_abstract_mesh(),
        jax.sharding.PartitionSpec())
    ids = topk_ids.reshape(-1)
    order = jnp.argsort(ids)
    group_sizes = jnp.bincount(ids, length=experts)
    rows = order // top_k

    sorted_x = x[rows]
    gu = jax.lax.ragged_dot(sorted_x, w_gate_up, group_sizes,
                            preferred_element_type=F32,
                            out_sharding=sharding).astype(BF16)
    gate, up = jnp.split(gu, 2, axis=-1)
    hidden = (jax.nn.silu(gate) * up).astype(BF16)
    y = jax.lax.ragged_dot(hidden, w_down, group_sizes,
                           preferred_element_type=F32,
                           out_sharding=sharding).astype(BF16)
    weights = topk_weights.reshape(-1)[order]
    contributions = (y.astype(F32) * weights[:, None]).astype(BF16)
    return jnp.zeros((tokens, hidden_size), BF16).at[rows].add(contributions)

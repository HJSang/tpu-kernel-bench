import jax
import jax.numpy as jnp

F32 = jnp.float32
BF16 = jnp.bfloat16


def run(x, topk_ids, topk_weights, w_gate_up, w_down):
    tokens, top_k = topk_ids.shape
    experts = w_gate_up.shape[0]
    flat_ids = topk_ids.reshape(-1)
    order = jnp.argsort(flat_ids, stable=True)
    group_sizes = jnp.bincount(flat_ids, length=experts)

    rows = order // top_k
    grouped_x = x[rows]
    gu = jax.lax.ragged_dot(grouped_x, w_gate_up, group_sizes,
                            preferred_element_type=F32,
                            out_sharding=jax.sharding.PartitionSpec()).astype(BF16)
    gate, up = jnp.split(gu, 2, axis=-1)
    hidden = (jax.nn.silu(gate) * up).astype(BF16)
    y = jax.lax.ragged_dot(hidden, w_down, group_sizes,
                           preferred_element_type=F32,
                           out_sharding=jax.sharding.PartitionSpec()).astype(BF16)
    weights = topk_weights.reshape(-1)[order]
    contributions = (y.astype(F32) * weights[:, None]).astype(BF16)

    by_slot = jnp.empty_like(contributions).at[order].set(contributions)
    return by_slot.reshape(tokens, top_k, -1).sum(axis=1, dtype=F32).astype(BF16)

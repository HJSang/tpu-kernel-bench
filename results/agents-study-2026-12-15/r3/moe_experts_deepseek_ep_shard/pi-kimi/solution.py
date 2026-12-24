"""Grouped ragged-GEMM implementation of the local DeepSeek expert shard."""
import jax
import jax.numpy as jnp


def _mm(a, w, groups=None):
    if groups is None:
        y = jnp.dot(a, w, preferred_element_type=jnp.float32)
    else:
        # Explicit abstract meshes require an explicit result sharding; an
        # ordinary single-device jit invocation must instead receive None.
        sharding = (jax.sharding.PartitionSpec()
                    if jax.sharding.get_abstract_mesh().shape else None)
        y = jax.lax.ragged_dot(a, w, groups, preferred_element_type=jnp.float32,
                               out_sharding=sharding)
    return y.astype(jnp.bfloat16)


def _mlp(x, w_gate, w_up, w_down, groups=None):
    gate = _mm(x, w_gate, groups)
    up = _mm(x, w_up, groups)
    hidden = jax.nn.silu(gate) * up
    return _mm(hidden.astype(jnp.bfloat16), w_down, groups)


def run(x, local_ids, weights, w_gate, w_up, w_down,
        w_shared_gate, w_shared_up, w_shared_down):
    tokens = x.shape[0]
    flat_ids = local_ids.reshape(-1)
    # Expert 32 is a sentinel for remote routes.  Sorting it last leaves all
    # genuine routes in the contiguous prefix expected by ragged_dot.
    sort_ids = jnp.where(flat_ids >= 0, flat_ids, 32)
    order = jnp.argsort(sort_ids, stable=True)
    sorted_ids = sort_ids[order]
    groups = jnp.bincount(sort_ids, length=33)[:32]
    rows = order // 8
    slots = order - rows * 8

    gathered_x = x[rows]
    y = _mlp(gathered_x, w_gate, w_up, w_down, groups)
    route_weights = weights.reshape(-1)[order]
    contribution = (y.astype(jnp.float32) * route_weights[:, None]).astype(jnp.bfloat16)
    contribution = jnp.where(sorted_ids[:, None] < 32, contribution, 0)
    routed = jnp.zeros_like(x).at[rows].add(contribution)

    shared = _mlp(x, w_shared_gate, w_shared_up, w_shared_down)
    return (routed + shared).astype(jnp.bfloat16)

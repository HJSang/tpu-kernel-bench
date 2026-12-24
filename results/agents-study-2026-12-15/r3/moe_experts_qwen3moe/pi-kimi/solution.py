"""Grouped expert matrix multiplications for Qwen3-MoE."""
import jax
import jax.numpy as jnp


if jax.default_backend() == "tpu":
    if jax.devices()[0].platform == "tpu":
        _SHARDING = jax.sharding.NamedSharding(jax.make_mesh((1,), ("x",)), jax.P())
    else:
        # lower_check supplies an abstract mesh; a concrete one is unavailable.
        _SHARDING = jax.P()
else:
    _SHARDING = None


def run(x, topk_ids, topk_weights, w_gate_up, w_down):
    tokens, top_k = topk_ids.shape
    experts = w_gate_up.shape[0]
    flat_ids = topk_ids.reshape(-1)
    order = jnp.argsort(flat_ids, stable=True)
    rows = jnp.arange(tokens * top_k, dtype=jnp.int32) // top_k
    slots = jnp.arange(tokens * top_k, dtype=jnp.int32) % top_k
    sorted_rows = rows[order]
    sorted_slots = slots[order]
    group_sizes = jnp.bincount(flat_ids, length=experts)

    x_grouped = x[sorted_rows]
    kwargs = {} if _SHARDING is None else {"out_sharding": _SHARDING}
    gu = jax.lax.ragged_dot(
        x_grouped, w_gate_up, group_sizes,
        preferred_element_type=jnp.float32,
        **kwargs,
    ).astype(jnp.bfloat16)
    gate, up = jnp.split(gu, 2, axis=-1)
    hidden = (jax.nn.silu(gate) * up).astype(jnp.bfloat16)
    y = jax.lax.ragged_dot(
        hidden, w_down, group_sizes,
        preferred_element_type=jnp.float32,
        **kwargs,
    ).astype(jnp.bfloat16)
    contributions = (y.astype(jnp.float32) * topk_weights[sorted_rows, sorted_slots, None]).astype(jnp.bfloat16)
    return jnp.zeros_like(x).at[sorted_rows].add(contributions)

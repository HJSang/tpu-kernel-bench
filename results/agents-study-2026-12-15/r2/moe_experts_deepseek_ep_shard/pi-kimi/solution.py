"""Expert-grouped DeepSeek MoE shard with statically tiled sparse MLPs."""
import jax
import jax.numpy as jnp


def mm(a, w):
    return jnp.dot(a, w, preferred_element_type=jnp.float32).astype(jnp.bfloat16)


def mlp(x, w_gate, w_up, w_down):
    return mm(jax.nn.silu(mm(x, w_gate)) * mm(x, w_up), w_down)


def run(x, local_ids, weights, w_gate, w_up, w_down,
        w_shared_gate, w_shared_up, w_shared_down):
    tokens, experts = x.shape[0], w_gate.shape[0]
    # Eight rows is the minimum MXU tile.  Larger prefill groups amortize
    # weight streaming and routing/scatter work over many routes.
    block = 160 if tokens >= 1024 else 8
    capacity = ((tokens + block - 1) // block) * block
    offsets = jnp.arange(block)

    def expert_body(expert, routed):
        selected = local_ids == expert
        rows, slots = jnp.nonzero(selected, size=capacity)
        count = jnp.count_nonzero(jnp.any(selected, axis=1))

        def route_block(index, total):
            start = index * block
            r = jax.lax.dynamic_slice(rows, (start,), (block,))
            s = jax.lax.dynamic_slice(slots, (start,), (block,))
            y = mlp(x[r], w_gate[expert], w_up[expert], w_down[expert])
            valid = start + offsets < count
            scale = jnp.where(valid, weights[r, s], 0.0)
            contribution = (y.astype(jnp.float32) * scale[:, None]).astype(jnp.bfloat16)
            return total.at[r].add(contribution)

        blocks = (count + block - 1) // block
        return jax.lax.fori_loop(0, blocks, route_block, routed)

    routed = jax.lax.fori_loop(0, experts, expert_body, jnp.zeros_like(x))
    shared = mlp(x, w_shared_gate, w_shared_up, w_shared_down)
    return (routed + shared).astype(jnp.bfloat16)

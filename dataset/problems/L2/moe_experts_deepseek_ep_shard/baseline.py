"""Sparse plain-JAX local experts with static-shape indexing, HF bf16 rounding, then the shared expert."""
import jax
import jax.numpy as jnp


def mm(a, w):
    return jnp.dot(a, w, preferred_element_type=jnp.float32).astype(jnp.bfloat16)


def mlp(x, w_gate, w_up, w_down):
    return mm(jax.nn.silu(mm(x, w_gate)) * mm(x, w_up), w_down)


def run(x, local_ids, weights, w_gate, w_up, w_down, w_shared_gate, w_shared_up, w_shared_down):
    tokens, experts = x.shape[0], w_gate.shape[0]

    def expert_body(expert, routed):
        selected = local_ids == expert
        rows, slots = jnp.nonzero(selected, size=tokens)
        count = jnp.count_nonzero(jnp.any(selected, axis=1))

        def route_body(index, total):
            row, slot = rows[index], slots[index]
            y = mlp(x[row], w_gate[expert], w_up[expert], w_down[expert])
            contribution = (y.astype(jnp.float32) * weights[row, slot]).astype(jnp.bfloat16)
            return total.at[row].add(contribution)

        return jax.lax.fori_loop(0, count, route_body, routed)

    routed = jax.lax.fori_loop(0, experts, expert_body, jnp.zeros_like(x))
    shared = mlp(x, w_shared_gate, w_shared_up, w_shared_down)
    return (routed + shared).astype(jnp.bfloat16)

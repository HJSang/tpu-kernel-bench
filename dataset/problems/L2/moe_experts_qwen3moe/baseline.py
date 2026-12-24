"""Plain JAX, looping over experts and their selected tokens with static-shape, JIT-able indexing."""
import jax
import jax.numpy as jnp

F32 = jnp.float32
BF16 = jnp.bfloat16


def mm(a, w):
    return jnp.dot(a, w, preferred_element_type=F32).astype(BF16)


def run(x, topk_ids, topk_weights, w_gate_up, w_down):
    tokens = x.shape[0]
    experts = w_gate_up.shape[0]

    def expert_body(expert, out):
        rows, slots = jnp.nonzero(topk_ids == expert, size=tokens)
        count = jnp.count_nonzero(jnp.any(topk_ids == expert, axis=1))

        def token_body(j, total):
            row, slot = rows[j], slots[j]
            gu = mm(x[row], w_gate_up[expert])
            gate, up = jnp.split(gu, 2, axis=-1)
            hidden = (jax.nn.silu(gate) * up).astype(BF16)
            y = mm(hidden, w_down[expert])
            contribution = (y.astype(F32) * topk_weights[row, slot]).astype(BF16)
            return total.at[row].add(contribution)

        return jax.lax.fori_loop(0, count, token_body, out)

    out = jnp.zeros_like(x)
    return jax.lax.fori_loop(0, experts, expert_body, out)

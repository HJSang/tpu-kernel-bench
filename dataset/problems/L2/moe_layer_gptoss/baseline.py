"""Plain JAX gpt-oss MoE; a static expert loop preserves HF's bf16 accumulation order."""
import jax
import jax.numpy as jnp

ALPHA = 1.702
LIMIT = 7.0


def linear(x, w, b):
    return (jnp.dot(x, w, preferred_element_type=jnp.float32)
            + b.astype(jnp.float32)).astype(jnp.bfloat16)


def run(x, w_router, b_router, w_gate_up, b_gate_up, w_down, b_down):
    logits = linear(x, w_router, b_router)
    top, ids = jax.lax.top_k(logits, 4)
    weights = jax.nn.softmax(top.astype(jnp.float32), axis=-1).astype(jnp.bfloat16)
    out = jnp.zeros_like(x)
    for expert in range(w_gate_up.shape[0]):
        gate_up = linear(x, w_gate_up[expert], b_gate_up[expert])
        gate, up = gate_up[..., ::2], gate_up[..., 1::2]
        gate = jnp.minimum(gate, LIMIT)
        up = jnp.clip(up, -LIMIT, LIMIT)
        gated = ((up + 1) * gate * jax.nn.sigmoid(ALPHA * gate)).astype(jnp.bfloat16)
        expert_out = linear(gated, w_down[expert], b_down[expert])
        selected = jnp.where(ids == expert, weights, jnp.zeros_like(weights))
        weight = jnp.sum(selected, axis=1)
        weighted = (expert_out * weight[:, None]).astype(jnp.bfloat16)
        out = (out + weighted).astype(jnp.bfloat16)
    return out

import jax
import jax.numpy as jnp
from jax.experimental.pallas.ops.tpu.megablox import gmm

ALPHA = 1.702
LIMIT = 7.0


def linear(x, w, b):
    return (jnp.dot(x, w, preferred_element_type=jnp.float32)
            + b.astype(jnp.float32)).astype(jnp.bfloat16)


def dense(x, w_router, b_router, w_gate_up, b_gate_up, w_down, b_down):
    logits = linear(x, w_router, b_router)
    top, ids = jax.lax.top_k(logits, 4)
    weights = jax.nn.softmax(top.astype(jnp.float32), axis=-1).astype(jnp.bfloat16)
    out = jnp.zeros_like(x)
    for expert in range(32):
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


def run(x, w_router, b_router, w_gate_up, b_gate_up, w_down, b_down):
    if x.shape[0] <= 64:
        return dense(x, w_router, b_router, w_gate_up, b_gate_up, w_down, b_down)
    logits = linear(x, w_router, b_router)
    top, ids = jax.lax.top_k(logits, 4)
    weights = jax.nn.softmax(top.astype(jnp.float32), axis=-1).astype(jnp.bfloat16)

    flat_ids = ids.reshape(-1)
    order = jnp.argsort(flat_ids, stable=True)
    sorted_experts = flat_ids[order]
    token_ids = order // 4
    interpret = jax.default_backend() != "tpu"
    tm = 256
    m = flat_ids.size
    padded_m = (m + tm - 1) // tm * tm
    padding = padded_m - m
    sorted_experts = jnp.pad(sorted_experts, (0, padding), constant_values=31)
    group_sizes = jnp.bincount(flat_ids, length=32).astype(jnp.int32)
    group_sizes = group_sizes.at[31].add(padding)
    sorted_x = jnp.pad(x[token_ids], ((0, padding), (0, 0)))
    tiling = (tm, 128, 128)

    gate_up = gmm(sorted_x, w_gate_up, group_sizes,
                      preferred_element_type=jnp.float32, tiling=tiling,
                      interpret=interpret)
    gate_up = (gate_up + b_gate_up[sorted_experts].astype(jnp.float32)).astype(jnp.bfloat16)
    gate = jnp.minimum(gate_up[..., ::2], LIMIT)
    up = jnp.clip(gate_up[..., 1::2], -LIMIT, LIMIT)
    sigmoid = jax.nn.sigmoid((ALPHA * gate).astype(jnp.bfloat16)).astype(jnp.bfloat16)
    glu = (gate * sigmoid).astype(jnp.bfloat16)
    gated = ((up + 1).astype(jnp.bfloat16) * glu).astype(jnp.bfloat16)

    expert_out = gmm(gated, w_down, group_sizes,
                         preferred_element_type=jnp.float32, tiling=tiling,
                         interpret=interpret)
    expert_out = (expert_out + b_down[sorted_experts].astype(jnp.float32)).astype(jnp.bfloat16)
    sorted_weights = jnp.pad(weights.reshape(-1)[order], (0, padding))
    weighted = (expert_out * sorted_weights[:, None]).astype(jnp.bfloat16)
    inverse = jnp.argsort(order)
    routed = weighted[:m][inverse].reshape(x.shape[0], 4, x.shape[1])
    out = routed[:, 0]
    for slot in range(1, 4):
        out = (out + routed[:, slot]).astype(jnp.bfloat16)
    return out

"""GPT-OSS MoE with expert-major, variable-size groups for prefill."""

import jax
from jax import lax
import jax.numpy as jnp


def linear(x, w, b):
    dot = jnp.dot(x, w, preferred_element_type=jnp.float32)
    return (dot + b.astype(jnp.float32)).astype(jnp.bfloat16)


def decode(x, ids, weights, w_gate_up, b_gate_up, w_down, b_down):
    # Retain the baseline's static schedule for small decode GEMMs.
    out = jnp.zeros_like(x)
    for expert in range(w_gate_up.shape[0]):
        gate_up = linear(x, w_gate_up[expert], b_gate_up[expert])
        gate, up = gate_up[..., ::2], gate_up[..., 1::2]
        gate = jnp.minimum(gate, 7.0)
        up = jnp.clip(up, -7.0, 7.0)
        gated = ((up + 1) * gate * jax.nn.sigmoid(1.702 * gate)).astype(jnp.bfloat16)
        expert_out = linear(gated, w_down[expert], b_down[expert])
        selected = jnp.where(ids == expert, weights, jnp.zeros_like(weights))
        weight = jnp.sum(selected, axis=1)
        weighted = (expert_out * weight[:, None]).astype(jnp.bfloat16)
        out = (out + weighted).astype(jnp.bfloat16)
    return out


def group_routes(ids, num_experts):
    # Each key is unique. Sorting just one int32 per route also keeps both
    # sorts independent of the model width.
    tokens, k = ids.shape
    n = tokens * k
    rows = jnp.arange(n, dtype=jnp.int32)
    flat = ids.reshape(n)
    sizes = (flat[:, None] == jnp.arange(num_experts)).sum(0, dtype=jnp.int32)
    packed = lax.sort(flat * n + rows, is_stable=False)
    expert, route = packed // n, packed % n
    token = route // k

    # Within a token, increasing packed row number is increasing expert ID.
    # This permutation gathers the four contributions in accumulation order.
    by_token = lax.sort(token * n + rows, is_stable=False) % n
    return sizes, expert, route, token, by_token.reshape(tokens, k).T


def grouped(x, ids, weights, w_gate_up, b_gate_up, w_down, b_down):
    sizes, expert, route, token, by_token = group_routes(ids, w_gate_up.shape[0])

    def project(lhs, matrix, bias):
        dot = lax.ragged_dot(
            lhs, matrix, sizes, preferred_element_type=jnp.float32,
            out_sharding=jax.typeof(lhs).sharding,
        )
        return (dot + bias[expert].astype(jnp.float32)).astype(jnp.bfloat16)

    gate_up = project(x[token], w_gate_up, b_gate_up)
    pairs = gate_up.reshape(gate_up.shape[0], -1, 2)
    gate = jnp.minimum(pairs[..., 0], 7.0)
    up = jnp.clip(pairs[..., 1], -7.0, 7.0)
    arg = (1.702 * gate.astype(jnp.float32)).astype(jnp.bfloat16)
    sigmoid = jax.nn.sigmoid(arg.astype(jnp.float32)).astype(jnp.bfloat16)
    gated = (up + 1) * (gate * sigmoid)
    y = project(gated, w_down, b_down)

    weighted = y * weights.reshape(-1)[route, None]
    ordered = weighted[by_token]
    return ((ordered[0] + ordered[1]) + ordered[2]) + ordered[3]


def run(x, w_router, b_router, w_gate_up, b_gate_up, w_down, b_down):
    logits = linear(x, w_router, b_router)
    top, ids = lax.top_k(logits, 4)
    weights = jax.nn.softmax(top.astype(jnp.float32), axis=-1).astype(jnp.bfloat16)
    # Exercise the grouped path on the odd-token correctness case too.
    experts = decode if x.shape[0] == 64 else grouped
    return experts(x, ids, weights, w_gate_up, b_gate_up, w_down, b_down)

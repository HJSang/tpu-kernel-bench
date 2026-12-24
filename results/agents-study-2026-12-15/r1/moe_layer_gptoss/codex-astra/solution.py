"""GPT-OSS MoE with blockwise expert dispatch for long sequences."""
import jax
from jax import lax
import jax.numpy as jnp


def _linear(x, w, b):
    acc = jnp.dot(x, w, preferred_element_type=jnp.float32)
    return (acc + b.astype(jnp.float32)).astype(jnp.bfloat16)


def _decode(x, ids, weights, w_gate_up, b_gate_up, w_down, b_down):
    # At 64 rows, keep the baseline's static, single pass over the weights.
    out = jnp.zeros_like(x)
    for expert in range(w_gate_up.shape[0]):
        gu = _linear(x, w_gate_up[expert], b_gate_up[expert])
        gate, up = gu[..., ::2], gu[..., 1::2]
        gate = jnp.minimum(gate, 7.0)
        up = jnp.clip(up, -7.0, 7.0)
        gated = ((up + 1) * gate * jax.nn.sigmoid(1.702 * gate)).astype(jnp.bfloat16)
        y = _linear(gated, w_down[expert], b_down[expert])
        weight = jnp.sum(jnp.where(ids == expert, weights, jnp.zeros_like(weights)), axis=1)
        weighted = (y * weight[:, None]).astype(jnp.bfloat16)
        out = (out + weighted).astype(jnp.bfloat16)
    return out


def _activation(gu):
    gate = jnp.minimum(gu[:, ::2], 7.0)
    up = jnp.clip(gu[:, 1::2], -7.0, 7.0)
    z = (1.702 * gate.astype(jnp.float32)).astype(jnp.bfloat16)
    sigmoid = jax.nn.sigmoid(z.astype(jnp.float32)).astype(jnp.bfloat16)
    return (up + 1) * (gate * sigmoid)


def _grouped(x, ids, weights, w_gate_up, b_gate_up, w_down, b_down):
    experts = w_gate_up.shape[0]
    tile = min(512, x.shape[0])
    routes = ids.size
    k = ids.shape[1]

    # Establish the final addition order before assigning each route a row.
    ids, weights = lax.sort_key_val(ids, weights, dimension=1)
    flat = ids.reshape(-1)
    order = jnp.argsort(flat, stable=False)
    sizes = jnp.sum(flat[:, None] == jnp.arange(experts)[None, :], axis=0)
    blocks = (sizes + tile - 1) // tile
    ends = jnp.cumsum(blocks)
    # Extra output rows preceding each expert, relative to the compact sort.
    padding = (ends - blocks) * tile - (jnp.cumsum(sizes) - sizes)

    # Splitting the routes at an expert boundary adds at most one block.
    capacity = (routes + tile - 1) // tile + experts - 1
    block_expert = jnp.sum(jnp.arange(capacity)[:, None] >= ends[None, :], axis=1)
    tokens = jnp.pad(order // k, (0, tile - 1))

    def project(i, result):
        e = block_expert[i]
        start = i * tile - padding[e]
        # A partial tile can read into the following group. Its extra results
        # occupy padding rows which are never selected by the inverse map.
        rows = lax.dynamic_slice_in_dim(tokens, start, tile)
        gu = _linear(x[rows], w_gate_up[e], b_gate_up[e])
        y = _linear(_activation(gu), w_down[e], b_down[e])
        return lax.dynamic_update_slice_in_dim(result, y, i * tile, axis=0)

    result = jnp.zeros((capacity * tile, x.shape[1]), dtype=x.dtype)
    result = lax.fori_loop(0, ends[-1], project, result)

    positions = jnp.argsort(order, stable=False).reshape(ids.shape) + padding[ids]
    out = jnp.zeros_like(x)
    for slot in range(k):
        y = result[positions[:, slot]]
        out = out + y * weights[:, slot, None]
    return out


def run(x, w_router, b_router, w_gate_up, b_gate_up, w_down, b_down):
    logits = _linear(x, w_router, b_router)
    top, ids = lax.top_k(logits, 4)
    weights = jax.nn.softmax(top.astype(jnp.float32), axis=-1).astype(jnp.bfloat16)
    if x.shape[0] == 64:
        return _decode(x, ids, weights, w_gate_up, b_gate_up, w_down, b_down)
    return _grouped(x, ids, weights, w_gate_up, b_gate_up, w_down, b_down)

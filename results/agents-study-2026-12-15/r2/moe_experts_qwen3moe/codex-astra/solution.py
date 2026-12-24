"""Grouped Qwen3-MoE inference on one TPU core."""

import jax
from jax import lax
import jax.numpy as jnp


def _grouped_mm(a, w, counts):
    return lax.ragged_dot(
        a, w, counts, preferred_element_type=jnp.float32,
        out_sharding=jax.typeof(a).sharding,
    ).astype(jnp.bfloat16)


def run(x, topk_ids, topk_weights, w_gate_up, w_down):
    tokens, k = topk_ids.shape
    ids = topk_ids.reshape(-1)
    experts = jnp.arange(w_gate_up.shape[0], dtype=jnp.int32)
    counts = jnp.sum(ids[:, None] == experts[None, :], axis=0, dtype=jnp.int32)

    # Pack the original route index into the low bits of each sort key.
    # At most 65536 routes and 128 experts fit comfortably in int32.
    bits = (ids.size - 1).bit_length()
    mask = (1 << bits) - 1
    pos = jnp.arange(ids.size, dtype=jnp.int32)
    routes = lax.sort((ids << bits) | pos, is_stable=False) & mask
    rows = routes // k

    gu = _grouped_mm(x[rows], w_gate_up, counts)
    gate, up = jnp.split(gu, 2, axis=-1)
    activated = jax.nn.silu(gate.astype(jnp.float32)).astype(jnp.bfloat16)
    y = _grouped_mm(activated * up, w_down, counts)
    scales = topk_weights.reshape(-1)[routes]
    contributions = (y.astype(jnp.float32) * scales[:, None]).astype(jnp.bfloat16)

    # Break ties within a token by position in expert order. Expert ids
    # are unique per token, so each run has k strictly ordered experts.
    order = lax.sort((rows << bits) | pos, is_stable=False) & mask
    values = contributions[order].reshape(tokens, k, x.shape[1])
    total = values[:, 0, :]
    for i in range(1, k):
        total = (total.astype(jnp.float32) +
                 values[:, i, :].astype(jnp.float32)).astype(jnp.bfloat16)
    return total

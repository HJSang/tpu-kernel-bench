"""Expert-major Qwen3 MoE using native TPU ragged matrix products."""

import jax
from jax import lax
import jax.numpy as jnp


def _routes(ids, weights, experts):
    tokens, k = ids.shape
    n = tokens * k
    flat_ids = ids.reshape(-1)
    pos = jnp.arange(n, dtype=jnp.int32)
    sizes = (flat_ids[:, None] == jnp.arange(experts)).sum(axis=0, dtype=jnp.int32)

    # A token visits each expert at most once, so these keys are unique.
    # Carry the actual fp32 router weights along with them.
    token_bits = (tokens - 1).bit_length()
    keys = (flat_ids << token_bits) | (pos // k)
    keys, weights = lax.sort_key_val(keys, weights.reshape(-1), is_stable=False)
    rows = keys & ((1 << token_bits) - 1)

    # Sorting by (token, grouped position) gives each token its k positions
    # in increasing expert order. The largest workload needs 13 + 16 bits.
    pos_bits = (n - 1).bit_length()
    by_token = lax.sort((rows << pos_bits) | pos, is_stable=False)
    restore = (by_token & ((1 << pos_bits) - 1)).reshape(tokens, k)
    return sizes, rows, weights, restore


def _project(x, w, sizes):
    return lax.ragged_dot(
        x, w, sizes, preferred_element_type=jnp.float32, out_sharding=jax.typeof(x).sharding
    ).astype(jnp.bfloat16)


def run(x, topk_ids, topk_weights, w_gate_up, w_down):
    sizes, rows, weights, restore = _routes(
        topk_ids, topk_weights, w_gate_up.shape[0]
    )
    grouped = jnp.take(x, rows, axis=0, mode="clip")
    gu = _project(grouped, w_gate_up, sizes)
    gate, up = jnp.split(gu, 2, axis=1)
    activated = jax.nn.silu(gate.astype(jnp.float32)).astype(jnp.bfloat16)
    hidden = (activated * up).astype(jnp.bfloat16)
    y = _project(hidden, w_down, sizes)
    weighted = (y.astype(jnp.float32) * weights[:, None]).astype(jnp.bfloat16)

    # Independent row gathers, with a sequential bf16 sum across the slots.
    out = jnp.take(weighted, restore[:, 0], axis=0, mode="clip")
    for i in range(1, topk_ids.shape[1]):
        out = out + jnp.take(weighted, restore[:, i], axis=0, mode="clip")
    return out

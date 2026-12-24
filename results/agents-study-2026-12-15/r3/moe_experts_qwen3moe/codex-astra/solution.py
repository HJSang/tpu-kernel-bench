"""Qwen3-MoE projections with expert-major batching."""

import jax
from jax import lax
import jax.numpy as jnp


BF16 = jnp.bfloat16
F32 = jnp.float32


def _activate(gu):
    gate, up = jnp.split(gu.astype(BF16), 2, axis=-1)
    silu = jax.nn.silu(gate.astype(F32)).astype(BF16)
    return (silu * up).astype(BF16)


def _combine(y, rows, weights):
    # Gather in rank-major order so that each summand is a [tokens, hidden]
    # slice. The order and the rounding between successive adds both matter.
    selected = y[rows.T]
    terms = (selected.astype(F32) * weights.T[..., None]).astype(BF16)
    out = terms[0]
    for i in range(1, terms.shape[0]):
        out = (out + terms[i]).astype(BF16)
    return out


def _small_batch(x, ids, weights, w_gate_up, w_down):
    # With <=64 tokens all rows already fit in a single MXU tile per
    # expert. Broadcast only the activations and use ordinary batched GEMMs.
    batch = jnp.broadcast_to(x, (w_gate_up.shape[0], *x.shape))
    gu = jnp.matmul(batch, w_gate_up, preferred_element_type=F32)
    y = jnp.matmul(_activate(gu), w_down, preferred_element_type=F32)
    ids, weights = lax.sort_key_val(ids, weights, dimension=1, is_stable=False)
    rows = ids * x.shape[0] + jnp.arange(x.shape[0])[:, None]
    return _combine(y.astype(BF16).reshape(-1, x.shape[1]), rows, weights)


def _routing(ids, weights, experts):
    # Each scalar sort key packs two integers. The low part is unique, so
    # neither sort needs stability. All keys fit in int32 at 8192 tokens.
    n = ids.size
    route = jnp.arange(n, dtype=jnp.int32)
    flat_ids = ids.reshape(-1)
    sizes = jnp.sum(flat_ids[:, None] == jnp.arange(experts), axis=0,
                    dtype=jnp.int32)

    # Sort by (expert, original route) to form the ragged GEMM input.
    grouped = lax.sort(flat_ids * n + route, is_stable=False)
    source = lax.rem(grouped, n)
    token = lax.div(source, ids.shape[1])

    # Within any token, the grouped row number is strictly increasing
    # with expert ID. Sorting (token, grouped row) therefore gives exactly
    # the required summation order, even if some experts have zero rows.
    ordered = lax.sort(token * n + route, is_stable=False)
    rows = lax.rem(ordered, n).reshape(ids.shape)
    return sizes, token, rows, weights.reshape(-1)[source[rows]]


def _prefill(x, ids, weights, w_gate_up, w_down):
    sizes, token, rows, ordered_weights = _routing(ids, weights, w_gate_up.shape[0])
    sharding = jax.sharding.NamedSharding(
        jax.sharding.get_abstract_mesh(), jax.sharding.PartitionSpec(None, None)
    )
    gu = lax.ragged_dot(x[token], w_gate_up, sizes, preferred_element_type=F32,
                        out_sharding=sharding)
    y = lax.ragged_dot(_activate(gu), w_down, sizes, preferred_element_type=F32,
                       out_sharding=sharding)
    return _combine(y.astype(BF16), rows, ordered_weights)


def run(x, topk_ids, topk_weights, w_gate_up, w_down):
    if x.shape[0] <= 64:
        return _small_batch(x, topk_ids, topk_weights, w_gate_up, w_down)
    return _prefill(x, topk_ids, topk_weights, w_gate_up, w_down)

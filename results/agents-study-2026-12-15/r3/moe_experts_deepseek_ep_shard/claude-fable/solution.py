"""DeepSeek-V3 EP-shard MoE experts: routes are grouped per expert and run as batched matmuls.

The baseline streams one expert's three weight matrices (88 MB) once per (token, route).  Here every
expert's routed tokens are gathered into fixed-capacity chunks, so the weights are streamed once per
chunk (normally once per hit expert), in ascending expert order.  A dynamic-trip-count loop over the
chunk schedule keeps shapes static while staying correct for any route distribution.
"""
import math

import jax
import jax.numpy as jnp
from jax import lax

BF16 = jnp.bfloat16
F32 = jnp.float32
I32 = jnp.int32


def _mm(a, w):
    return jnp.dot(a, w, preferred_element_type=F32).astype(BF16)


def _mlp(x, w_gate, w_up, w_down):
    gate = _mm(x, w_gate).astype(F32)
    up = _mm(x, w_up).astype(F32)
    act = jax.nn.silu(gate).astype(BF16).astype(F32)
    hidden = (act * up).astype(BF16)
    return _mm(hidden, w_down)


def _chunk_rows(tokens, experts):
    """Rows per chunk, from shapes alone: about mean + 4 sigma of the per-expert route count."""
    mean = tokens / experts
    if mean <= 4.0:
        rows = 4
    else:
        rows = int(math.ceil((mean + 4.0 * math.sqrt(mean)) / 16.0)) * 16
    return max(1, min(rows, tokens))


def run(x, local_ids, weights, w_gate, w_up, w_down, w_shared_gate, w_shared_up, w_shared_down):
    tokens, width = x.shape
    experts = w_gate.shape[0]
    rows = _chunk_rows(tokens, experts)

    # Per-expert routing tables: [experts, tokens].
    expert_ids = jnp.arange(experts, dtype=local_ids.dtype)
    match = local_ids[None, :, :] == expert_ids[:, None, None]
    hit = jnp.any(match, axis=2)
    route_w = jnp.sum(jnp.where(match, weights.astype(F32)[None, :, :], F32(0)), axis=2)
    rank = jnp.cumsum(hit.astype(I32), axis=1)  # 1-based rank of each hit token within its expert
    counts = rank[:, -1]
    n_chunks = (counts + (rows - 1)) // rows
    chunk_end = jnp.cumsum(n_chunks)
    total_chunks = chunk_end[-1]
    slot = jnp.arange(rows, dtype=I32)

    def body(i, routed):
        expert = jnp.minimum(jnp.sum((chunk_end <= i).astype(I32)), experts - 1)
        first = jnp.take(chunk_end, expert) - jnp.take(n_chunks, expert)
        target = (i - first) * rows + slot  # 0-based ranks handled by this chunk
        rank_e = lax.dynamic_index_in_dim(rank, expert, 0, keepdims=False)
        w_e = lax.dynamic_index_in_dim(route_w, expert, 0, keepdims=False)
        # Token index of the (target+1)-th hit; == tokens when the expert has fewer routes.
        idx = jnp.sum((rank_e[None, :] <= target[:, None]).astype(I32), axis=1)
        gather_idx = jnp.minimum(idx, tokens - 1)
        scatter_idx = jnp.where(idx < tokens, idx, tokens + slot)  # padding goes to scratch rows

        xg = jnp.take(x, gather_idx, axis=0, mode="clip")
        y = _mlp(
            xg,
            lax.dynamic_index_in_dim(w_gate, expert, 0, keepdims=False),
            lax.dynamic_index_in_dim(w_up, expert, 0, keepdims=False),
            lax.dynamic_index_in_dim(w_down, expert, 0, keepdims=False),
        )
        w = jnp.take(w_e, gather_idx, mode="clip")
        contribution = (y.astype(F32) * w[:, None]).astype(BF16)
        return routed.at[scatter_idx].add(
            contribution, indices_are_sorted=True, unique_indices=True, mode="promise_in_bounds"
        )

    routed = lax.fori_loop(0, total_chunks, body, jnp.zeros((tokens + rows, width), BF16))
    shared = _mlp(x, w_shared_gate, w_shared_up, w_shared_down)
    return (routed[:tokens] + shared).astype(BF16)

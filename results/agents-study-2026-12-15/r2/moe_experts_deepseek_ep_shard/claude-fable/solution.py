"""DeepSeek-V3 EP-shard MoE experts: tokens grouped per expert, one batched MLP per (expert, chunk).

The baseline runs one single-token MLP (three 29 MB weight passes) per local route. Here the routes of
one expert are gathered into a fixed-size chunk of rows, so the expert's weights are streamed once per
chunk instead of once per route. Chunks are visited in ascending expert order and a token appears at
most once per expert, so the bf16 accumulation order of the contract is kept exactly.
"""
import math

import jax
import jax.numpy as jnp
from jax import lax

F32 = jnp.float32
BF16 = jnp.bfloat16


def _mm(a, w):
    return jnp.dot(a, w, preferred_element_type=F32).astype(BF16)


def _mlp(x, w_gate, w_up, w_down):
    gate = _mm(x, w_gate)
    up = _mm(x, w_up)
    act = jax.nn.silu(gate.astype(F32)).astype(BF16)
    hidden = (act.astype(F32) * up.astype(F32)).astype(BF16)
    return _mm(hidden, w_down)


def _chunk_rows(tokens, experts):
    # Routes per expert are ~Binomial(tokens, 1/experts): cover mean + 2.8 sigma in one chunk, so a
    # second chunk for the same expert is rare. Any distribution stays correct (more chunks).
    mean = tokens / experts
    rows = int(math.ceil((mean + 2.8 * math.sqrt(mean)) / 8.0)) * 8
    return max(8, rows)


def _run(x, local_ids, weights, w_gate, w_up, w_down, w_shared_gate, w_shared_up, w_shared_down, chunk):
    tokens = x.shape[0]
    experts = w_gate.shape[0]
    i32 = jnp.int32

    # Per-expert membership, route weight and running rank of every token: [experts, tokens].
    hit = local_ids[None, :, :] == jnp.arange(experts, dtype=i32)[:, None, None]
    member = jnp.any(hit, axis=2)
    route_w = jnp.sum(jnp.where(hit, weights[None, :, :].astype(F32), 0.0), axis=2)
    rank = jnp.cumsum(member.astype(i32), axis=1)  # rank[e, t] = routes of e among tokens 0..t
    counts = rank[:, -1]
    n_chunks = (counts + (chunk - 1)) // chunk
    chunk_end = jnp.cumsum(n_chunks)  # [experts]
    total = chunk_end[-1]

    lanes = jnp.arange(chunk, dtype=i32)

    def cond(state):
        return state[0] < total

    def body(state):
        i, routed = state
        e = jnp.sum((chunk_end <= i).astype(i32))  # expert owning chunk i (ascending)
        e = jnp.minimum(e, experts - 1)
        first = lax.dynamic_index_in_dim(chunk_end, e, 0, keepdims=False) - \
            lax.dynamic_index_in_dim(n_chunks, e, 0, keepdims=False)
        r = (i - first) * chunk + lanes  # route ranks of this chunk within expert e
        rank_e = lax.dynamic_index_in_dim(rank, e, 0, keepdims=False)
        w_e = lax.dynamic_index_in_dim(route_w, e, 0, keepdims=False)
        count_e = lax.dynamic_index_in_dim(counts, e, 0, keepdims=False)
        # Token holding the r-th route of expert e: the number of tokens whose running rank is <= r.
        idx = jnp.sum((rank_e[None, :] <= r[:, None]).astype(i32), axis=1)
        valid = r < count_e
        gather_idx = jnp.minimum(idx, tokens - 1)
        xc = jnp.take(x, gather_idx, axis=0, mode="clip")
        wc = jnp.where(valid, jnp.take(w_e, gather_idx, axis=0, mode="clip"), 0.0)
        y = _mlp(xc,
                 lax.dynamic_index_in_dim(w_gate, e, 0, keepdims=False),
                 lax.dynamic_index_in_dim(w_up, e, 0, keepdims=False),
                 lax.dynamic_index_in_dim(w_down, e, 0, keepdims=False))
        contribution = (y.astype(F32) * wc[:, None]).astype(BF16)
        # Padding lanes land in the scratch rows [tokens, tokens + chunk): indices stay in bounds,
        # unique and ascending.
        scatter_idx = jnp.where(valid, idx, tokens + lanes)
        routed = routed.at[scatter_idx].add(contribution, indices_are_sorted=True, unique_indices=True,
                                            mode="promise_in_bounds")
        return i + 1, routed

    routed0 = jnp.zeros((tokens + chunk, x.shape[1]), BF16)
    _, routed = lax.while_loop(cond, body, (jnp.zeros((), i32), routed0))
    shared = _mlp(x, w_shared_gate, w_shared_up, w_shared_down)
    return (routed[:tokens].astype(F32) + shared.astype(F32)).astype(BF16)


def run(x, local_ids, weights, w_gate, w_up, w_down, w_shared_gate, w_shared_up, w_shared_down):
    chunk = _chunk_rows(x.shape[0], w_gate.shape[0])
    return _run(x, local_ids, weights, w_gate, w_up, w_down, w_shared_gate, w_shared_up, w_shared_down,
                chunk)

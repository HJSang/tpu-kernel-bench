"""Qwen3-MoE selected experts: expert-grouped blocks, weights streamed once per expert.

Token/slot pairs are grouped by expert into fixed-size row blocks (each expert's group is padded to a
whole number of blocks). One Pallas kernel walks the blocks; the block's expert id is a prefetched
scalar that drives the weight BlockSpecs, so each used expert's fused gate/up and down matrices are
DMA'd from HBM to VMEM once and reused by all of that expert's blocks. Every block is two dense MXU
matmuls. Contributions are gathered back per token in ascending expert order and accumulated with a
bf16 rounding after each addition, as the contract specifies.
"""
import functools
import math

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

F32 = jnp.float32
BF16 = jnp.bfloat16
I32 = jnp.int32

_MAX_BLOCK_ROWS = 304          # keeps blocks + temporaries well inside VMEM next to the weights
_VMEM_LIMIT = 56 * 1024 * 1024


def _block_rows(tokens, top_k, experts):
    """Rows per block, from shapes only: about one block per expert under uniform routing."""
    mean = tokens * top_k / experts
    cap = mean + 2.9 * math.sqrt(mean * max(1.0 - top_k / experts, 0.0))
    parts = max(1, math.ceil(cap / _MAX_BLOCK_ROWS))
    return max(8, 8 * math.ceil(cap / parts / 8))


def _expert_kernel(e_ref, n_ref, x_ref, wgu_ref, wd_ref, o_ref, *, inter):
    del e_ref  # only used by the index maps

    @pl.when(pl.program_id(0) < n_ref[0])
    def _():
        gu = jnp.dot(x_ref[...], wgu_ref[0], preferred_element_type=F32)
        gu = gu.astype(BF16).astype(F32)
        gate = gu[:, :inter]
        up = gu[:, inter:]
        act = (gate / (1.0 + jnp.exp(-gate))).astype(BF16).astype(F32)
        hidden = (act * up).astype(BF16)
        y = jnp.dot(hidden, wd_ref[0], preferred_element_type=F32)
        o_ref[...] = y.astype(BF16)


def _expert_blocks(block_expert, n_used, xs, w_gate_up, w_down, rows):
    """ys[b*rows:(b+1)*rows] = expert block_expert[b] applied to xs block b, for b < n_used."""
    hidden = xs.shape[1]
    gate_up = w_gate_up.shape[2]
    inter = w_down.shape[1]
    n_blocks = xs.shape[0] // rows
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=2,
        grid=(n_blocks,),
        in_specs=[
            pl.BlockSpec((rows, hidden), lambda b, e, n: (b, 0)),
            pl.BlockSpec((1, hidden, gate_up), lambda b, e, n: (e[b], 0, 0)),
            pl.BlockSpec((1, inter, hidden), lambda b, e, n: (e[b], 0, 0)),
        ],
        out_specs=pl.BlockSpec((rows, hidden), lambda b, e, n: (b, 0)),
    )
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        functools.partial(_expert_kernel, inter=inter),
        grid_spec=grid_spec,
        out_shape=jax.ShapeDtypeStruct(xs.shape, BF16),
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=_VMEM_LIMIT),
        **kwargs,
    )(block_expert, n_used, xs, w_gate_up, w_down)


def run(x, topk_ids, topk_weights, w_gate_up, w_down):
    tokens, hidden = x.shape
    top_k = topk_ids.shape[1]
    experts = w_gate_up.shape[0]
    pairs = tokens * top_k
    rows = _block_rows(tokens, top_k, experts)
    # sum_e ceil(count_e / rows) can never exceed this, whatever the routing
    n_blocks = (pairs + experts * (rows - 1)) // rows

    ids = topk_ids.astype(I32)
    onehot = ids[:, :, None] == jnp.arange(experts, dtype=I32)          # [T, k, E]
    member = jnp.any(onehot, axis=1).astype(I32)                         # [T, E]
    seen = jnp.cumsum(member, axis=0, dtype=I32)                         # inclusive, per expert
    counts = seen[-1]
    blocks_per = (counts + (rows - 1)) // rows
    block_end = jnp.cumsum(blocks_per, dtype=I32)
    block_start = block_end - blocks_per
    n_used = block_end[-1]

    # row of pair (t, k) in the expert-grouped, block-padded layout (token order inside an expert)
    base = (seen - member) + (block_start * rows)[None, :]              # [T, E]
    dest = jnp.sum(jnp.where(onehot, base[:, None, :], 0), axis=-1, dtype=I32)   # [T, k]

    # expert of every block; unused trailing blocks repeat the last used expert (no weight refetch)
    b_idx = jnp.minimum(jnp.arange(n_blocks, dtype=I32), n_used - 1)
    block_expert = jnp.sum(block_end[None, :] <= b_idx[:, None], axis=1, dtype=I32)
    block_expert = jnp.minimum(block_expert, experts - 1)

    token_of_pair = jnp.broadcast_to(jnp.arange(tokens, dtype=I32)[:, None], (tokens, top_k))
    row_token = jnp.zeros((n_blocks * rows,), I32).at[dest.reshape(-1)].set(
        token_of_pair.reshape(-1), mode="promise_in_bounds", unique_indices=True)
    xs = x.at[row_token].get(mode="promise_in_bounds")       # [n_blocks*rows, H]

    ys = _expert_blocks(block_expert, jnp.reshape(n_used, (1,)), xs, w_gate_up, w_down, rows)

    # per token: slots in ascending expert order
    order = jnp.sum(ids[:, None, :] < ids[:, :, None], axis=-1, dtype=I32)        # rank of slot k
    pick = order[:, None, :] == jnp.arange(top_k, dtype=I32)[None, :, None]       # [T, r, k]
    dest_sorted = jnp.sum(jnp.where(pick, dest[:, None, :], 0), axis=-1, dtype=I32)
    w_sorted = jnp.sum(jnp.where(pick, topk_weights.astype(F32)[:, None, :], 0.0), axis=-1)

    out = None
    for r in range(top_k):
        y = ys.at[dest_sorted[:, r]].get(mode="promise_in_bounds")
        contribution = (y.astype(F32) * w_sorted[:, r, None]).astype(BF16)
        if out is None:
            out = contribution
        else:
            out = (out.astype(F32) + contribution.astype(F32)).astype(BF16)
    return out

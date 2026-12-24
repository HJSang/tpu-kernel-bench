"""Qwen3-MoE selected experts for TPU v7x: expert-grouped rows, one weight stream per expert.

Plan (shapes only decide the layout):
  1. XLA: counting-sort the (token, slot) pairs by expert into a block-padded row layout. Every block of
     B rows belongs to one expert; an expert with c tokens owns ceil(c / B) consecutive blocks.
  2. Pallas: a 1-D grid over blocks. The expert weights are selected by a scalar-prefetched block->expert
     table, so each expert's [2048,1536] and [768,2048] matrices are DMA'd to VMEM once and reused for
     all of its blocks; gate/up matmul, SiLU, product and down matmul are fused on the MXU/VPU.
  3. XLA: per token, gather its eight rows in ascending expert order, scale by the routing weight and
     accumulate with a bf16 rounding after every step (the contract's order).
"""
import math

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

F32 = jnp.float32
BF16 = jnp.bfloat16

_MAX_BLOCK_ROWS = 256
_VMEM_LIMIT = 56 * 1024 * 1024


def _block_rows(tokens, top_k, experts):
    """Rows per block: an expert's expected load plus 2.5 sigma under uniform routing, split into equal
    blocks of at most _MAX_BLOCK_ROWS rows, rounded up to the 16-row bf16 tile. Any routing is still
    handled (an expert simply takes more blocks); this only tunes how many blocks a typical one needs."""
    p = min(1.0, top_k / experts)
    load = tokens * p + 2.5 * math.sqrt(tokens * p * (1.0 - p))
    load = max(1.0, min(float(tokens), load))
    parts = max(1, math.ceil(load / _MAX_BLOCK_ROWS))
    rows = math.ceil(load / parts)
    return 16 * math.ceil(rows / 16)


def _expert_kernel(blk_expert_ref, n_used_ref, x_ref, wgu_ref, wd_ref, o_ref):
    del blk_expert_ref
    inter = wd_ref.shape[1]

    @pl.when(pl.program_id(0) < n_used_ref[0])
    def _():
        gu = jnp.dot(x_ref[...], wgu_ref[0], preferred_element_type=F32).astype(BF16)
        gate = gu[:, :inter].astype(F32)
        up = gu[:, inter:].astype(F32)
        act = (gate * jax.nn.sigmoid(gate)).astype(BF16).astype(F32)
        hidden = (act * up).astype(BF16)
        y = jnp.dot(hidden, wd_ref[0], preferred_element_type=F32)
        o_ref[...] = y.astype(BF16)


def run(x, topk_ids, topk_weights, w_gate_up, w_down):
    tokens, hidden_size = x.shape
    top_k = topk_ids.shape[1]
    experts, _, gate_up = w_gate_up.shape
    inter = w_down.shape[1]

    rows_per_block = _block_rows(tokens, top_k, experts)
    # sum_e ceil(c_e / B) is bounded by both of these for any routing with unique ids per token.
    n_blocks = min((tokens * top_k + experts * (rows_per_block - 1)) // rows_per_block,
                   experts * math.ceil(tokens / rows_per_block))
    n_blocks = max(1, n_blocks)
    n_rows = n_blocks * rows_per_block

    ids = topk_ids.astype(jnp.int32)

    # ---- routing layout (small integer work) ----
    expert_range = jnp.arange(experts, dtype=jnp.int32)
    member = jnp.any(ids[:, :, None] == expert_range[None, None, :], axis=1).astype(jnp.int32)  # [T, E]
    running = jnp.cumsum(member, axis=0)                      # inclusive count of earlier tokens per expert
    counts = running[-1]                                      # [E]
    rank = jnp.take_along_axis(running, ids, axis=1) - 1      # [T, K] position inside the expert's group
    blocks_per_expert = (counts + (rows_per_block - 1)) // rows_per_block
    block_end = jnp.cumsum(blocks_per_expert)
    block_start = block_end - blocks_per_expert
    n_used = block_end[-1]
    pos = block_start[ids] * rows_per_block + rank            # [T, K] padded row of every pair (unique)

    block_ids = jnp.minimum(jnp.arange(n_blocks, dtype=jnp.int32), n_used - 1)
    blk_expert = jnp.sum((block_end[None, :] <= block_ids[:, None]).astype(jnp.int32), axis=1)
    blk_expert = jnp.clip(blk_expert, 0, experts - 1).astype(jnp.int32)

    token_of_pair = jnp.broadcast_to(jnp.arange(tokens, dtype=jnp.int32)[:, None], (tokens, top_k))
    row_token = jnp.zeros((n_rows,), jnp.int32).at[pos.reshape(-1)].set(
        token_of_pair.reshape(-1), unique_indices=True, mode="promise_in_bounds")
    xs = jnp.take(x, row_token, axis=0, mode="clip")          # [n_rows, H] rows grouped by expert

    # ---- fused expert MLP, one expert's weights resident in VMEM at a time ----
    interpret = pltpu.InterpretParams() if jax.default_backend() != "tpu" else False
    ys = pl.pallas_call(
        _expert_kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(n_blocks,),
            in_specs=[
                pl.BlockSpec((rows_per_block, hidden_size), lambda b, e, n: (b, 0)),
                pl.BlockSpec((1, hidden_size, gate_up), lambda b, e, n: (e[b], 0, 0)),
                pl.BlockSpec((1, inter, hidden_size), lambda b, e, n: (e[b], 0, 0)),
            ],
            out_specs=pl.BlockSpec((rows_per_block, hidden_size), lambda b, e, n: (b, 0)),
        ),
        out_shape=jax.ShapeDtypeStruct((n_rows, hidden_size), BF16),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=_VMEM_LIMIT,
        ),
        interpret=interpret,
    )(blk_expert, jnp.reshape(n_used, (1,)).astype(jnp.int32), xs, w_gate_up, w_down)

    # ---- per-token accumulation in ascending expert order, bf16 after every step ----
    # Slot k is the order[t, k]-th smallest expert of its token (ids are unique within a token).
    order = jnp.sum((ids[:, None, :] < ids[:, :, None]).astype(jnp.int32), axis=2)       # [T, K]
    step_range = jnp.arange(top_k, dtype=jnp.int32)
    onehot = order[:, None, :] == step_range[None, :, None]                              # [T, step, slot]
    pos_sorted = jnp.sum(jnp.where(onehot, pos[:, None, :], 0), axis=2).astype(jnp.int32)
    w_sorted = jnp.sum(jnp.where(onehot, topk_weights.astype(F32)[:, None, :], 0.0), axis=2)
    out = None
    for k in range(top_k):
        y = jnp.take(ys, pos_sorted[:, k], axis=0, mode="clip").astype(F32)
        contribution = (y * w_sorted[:, k:k + 1]).astype(BF16)
        if out is None:
            out = contribution
        else:
            out = (out.astype(F32) + contribution.astype(F32)).astype(BF16)
    return out

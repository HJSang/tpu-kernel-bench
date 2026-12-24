# SPDX-License-Identifier: Apache-2.0
# Adapted from SGLang-TorchTPU's sglang_tpu/kernels/router_topk.py
# (sgl-project/sglang-torchtpu, commit 9836f74c7a). Changes include
# two-stage ranking, parallel selection reductions and packed output assembly.
"""Small-batch biased sigmoid routing, fused in one TensorCore program."""

import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _pack(lane, scores):
    # The upper half orders ties by ID. The lower half stores the original
    # BF16 score. Biased choices stay separate at full FP32 precision.
    bits = lax.bitcast_convert_type(scores, jnp.int32) >> 16
    return lane * 65536 + (bits & 0xFFFF)


def _rank_one(choice, scores, key, k):
    """Local rank in each 128-wide tile, then count cross-tile predecessors."""
    experts = choice.shape[1]
    n = experts // 128
    columns = jnp.transpose(jnp.broadcast_to(choice, (8, experts)))[:, :1]
    columns = jnp.broadcast_to(columns, (experts, 128))
    earlier = (lax.broadcasted_iota(jnp.int32, (128, 128), 0)
               < lax.broadcasted_iota(jnp.int32, (128, 128), 1))
    slot = lax.broadcasted_iota(jnp.int32, (k, 128), 0)

    rows, ranks, leaders = [], [], []
    for i in range(n):
        start = i * 128
        row = choice[:, start:start + 128]
        rows.append(row)
        c = columns[start:start + 128, :]
        x = jnp.broadcast_to(row, (128, 128))
        wins = (c > x) | ((c == x) & earlier)
        partial = jnp.sum(wins.astype(jnp.int32).reshape(16, 8, 128), axis=0)
        rank = jnp.sum(partial, axis=0, keepdims=True)
        ranks.append(rank)
        # Each local rank occurs exactly once. Keep FP32 choices for the
        # merge, already oriented for broadcast down the sublanes.
        leader = jnp.sum(jnp.where(rank == slot, row, 0.), axis=1, keepdims=True)
        leaders.append(jnp.broadcast_to(leader, (k, 128)))

    merged = []
    for i in range(n):
        x = jnp.broadcast_to(rows[i], (k, 128))
        counts = jnp.zeros((8, 128), jnp.int32)
        for j in range(n):
            if i == j:
                continue
            # All IDs in a preceding tile beat this tile on exact ties.
            before = leaders[j] >= x if j < i else leaders[j] > x
            counts += jnp.sum(before.astype(jnp.int32).reshape(k // 8, 8, 128), axis=0)
        # Dropping anyone beyond a tile's top k cannot change a rank < k:
        # the k retained entries of that tile would also precede us.
        merged.append(ranks[i] + jnp.sum(counts, axis=0, keepdims=True))

    rank = jnp.concatenate(merged, axis=1)
    hit = rank == lax.broadcasted_iota(jnp.int32, (k, experts), 0)
    selected = jnp.sum(jnp.where(hit, key, 0), axis=1, keepdims=True)
    result = jnp.transpose(jnp.broadcast_to(selected, (k, 128)))[:1, :k]
    # Start normalization in parallel with the output reduction and transpose.
    total = jnp.sum(jnp.where(rank < k, scores, 0.), axis=1, keepdims=True)
    return result, total


def _lookahead(choice, key, col, no_key, k):
    """Maintain the current maximum instead of reducing again after masking."""
    top = jnp.max(choice, axis=1, keepdims=True)
    selected = jnp.zeros(col.shape, jnp.int32)
    for r in range(k):
        tied = choice == top
        # All three reductions consume the same mask and are independent.
        best = jnp.min(jnp.where(tied, key, no_key), axis=1, keepdims=True)
        if r + 1 < k:
            count = jnp.sum(tied.astype(jnp.int32), axis=1, keepdims=True)
            lower = jnp.max(jnp.where(tied, -jnp.inf, choice), axis=1, keepdims=True)
            top = jnp.where(count > 1, top, lower)
            choice = jnp.where(key == best, -jnp.inf, choice)
        selected = jnp.where(col == r, best, selected)
    return selected


def _iterative(choice, scores, lane, col, no_key, k):
    """Shipped two-reduction loop for larger batches."""
    ids = jnp.zeros(col.shape, jnp.int32)
    weights = jnp.zeros(col.shape, jnp.float32)
    key = _pack(lane, scores)
    for r in range(k):
        m = jnp.max(choice, axis=-1, keepdims=True)
        best = jnp.min(jnp.where(choice == m, key, no_key), axis=-1, keepdims=True)
        idx = best >> 16
        w = lax.bitcast_convert_type((best & 0xFFFF) << 16, jnp.float32)
        ids = jnp.where(col == r, idx, ids)
        weights = jnp.where(col == r, w, weights)
        choice = jnp.where(lane == idx, jnp.float32(-jnp.inf), choice)
    return weights, ids


def _router(logits_ref, bias_ref, w_ref, ids_ref):
    tokens, experts = logits_ref.shape
    k = w_ref.shape[1]
    logits = logits_ref[...]
    sigmoid = 1.0 / (1.0 + jnp.exp(-logits.astype(jnp.float32)))
    scores = sigmoid.astype(logits.dtype).astype(jnp.float32)
    choice = scores + bias_ref[...].reshape(1, -1).astype(jnp.float32)
    lane = jnp.broadcast_to(jnp.arange(experts, dtype=jnp.int32)[None, :], choice.shape)
    col = jnp.broadcast_to(jnp.arange(k, dtype=jnp.int32)[None, :], (tokens, k))

    no_key = jnp.int32(experts * 65536)
    if tokens == 1 and experts == 896:
        packed, total = _rank_one(choice, scores, _pack(lane, scores), k)
        ids = packed >> 16
        weights = lax.bitcast_convert_type(packed << 16, jnp.float32)
    else:
        if experts == 896 and tokens <= 16:
            packed = _lookahead(choice, _pack(lane, scores), col, no_key, k)
            ids = packed >> 16
            weights = lax.bitcast_convert_type(packed << 16, jnp.float32)
        else:
            weights, ids = _iterative(choice, scores, lane, col, no_key, k)
        total = jnp.sum(weights, axis=-1, keepdims=True)
    w_ref[...] = (weights / (total + 1e-20)) * 2.5
    ids_ref[...] = ids


def run(logits, bias):
    tokens, experts = logits.shape
    k = 16 if experts == 896 else 8
    output = (tokens, k)

    def full(shape):
        return pl.BlockSpec(shape, lambda i: (0,) * len(shape))

    return pl.pallas_call(
        _router,
        out_shape=(jax.ShapeDtypeStruct(output, jnp.float32),
                   jax.ShapeDtypeStruct(output, jnp.int32)),
        grid=(1,),
        in_specs=[full(logits.shape), full(bias.shape)],
        out_specs=(full(output), full(output)),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=4 * 1024 * 1024, allow_input_fusion=[True, False]
        ),
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else False,
        name=f"router_topk_{k}_of_{experts}",
    )(logits, bias)

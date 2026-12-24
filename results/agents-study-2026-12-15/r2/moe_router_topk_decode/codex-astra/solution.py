# SPDX-License-Identifier: Apache-2.0
# Rank and serial selection paths adapted from SGLang-TorchTPU,
# sglang_tpu/kernels/router_topk.py at 9836f74c7a (Apache-2.0).
# Changes include the pipelined selector, static dispatch and a shared epilogue.
"""Fused sigmoid routing for small decode batches."""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _payload(scores, lane):
    # Only the upper 16 bits are significant after the BF16 round trip.
    bits = jax.lax.bitcast_convert_type(scores, jnp.int32) >> 16
    return lane * 65536 + (bits & 0xFFFF)


def _pipelined(choice, scores, lane, slot, k):
    """Run distinct-value selection and stable tie extraction concurrently."""
    payload = _payload(scores, lane)
    # Each queue entry has a 5-bit priority above the (ID, score) payload.
    # Priorities 1..16 give normal positive f32 bit patterns for every ID.
    # Thus we can use floating point min without rounding any part of the key.
    empty = jnp.float32(jnp.inf)
    queue = jnp.full_like(choice, empty)
    result = jnp.zeros_like(slot)
    remaining = choice
    peak = jnp.max(remaining, axis=1, keepdims=True)
    for r in range(k):
        # Use the original choices for this comparison. If distinct levels
        # run out, peak is -inf and no finite expert reenters the queue.
        add = choice == peak
        if r + 1 < k:
            remaining = jnp.where(add, -jnp.inf, remaining)
            peak = jnp.max(remaining, axis=1, keepdims=True)

        # Group r contains at least one expert unless all have been
        # admitted. Consequently a winner is ready on every iteration.
        key = jax.lax.bitcast_convert_type(payload + ((r + 1) << 26), jnp.float32)
        queue = jnp.where(add, key, queue)
        best = jnp.min(queue, axis=1, keepdims=True)
        queue = jnp.where(queue == best, empty, queue)
        packed = jax.lax.bitcast_convert_type(best, jnp.int32)
        result = jnp.where(slot == r, packed, result)

    ids = (result >> 16) & 1023
    weights = jax.lax.bitcast_convert_type(result << 16, jnp.float32)
    return weights, ids


def _serial(choice, scores, lane, slot, k):
    """Use the shipped max/min path for the largest batch."""
    ids = jnp.zeros_like(slot)
    weights = jnp.zeros(slot.shape, jnp.float32)
    payload = _payload(scores, lane)
    no_key = jnp.int32(choice.shape[1] * 65536)
    for r in range(k):
        m = jnp.max(choice, axis=-1, keepdims=True)
        best = jnp.min(jnp.where(choice == m, payload, no_key), axis=-1, keepdims=True)
        idx = best >> 16
        w = jax.lax.bitcast_convert_type((best & 0xFFFF) << 16, jnp.float32)
        ids = jnp.where(slot == r, idx, ids)
        weights = jnp.where(slot == r, w, weights)
        choice = jnp.where(lane == idx, jnp.float32(-jnp.inf), choice)
    return weights, ids


def _one_token(choice, scores, k):
    """Count the experts preceding each expert, in tiles of 128."""
    experts = choice.shape[1]
    tiles = experts // 128
    col = jnp.transpose(jnp.broadcast_to(choice, (8, experts)))[:, 0:1]
    col = jnp.broadcast_to(col, (experts, 128))
    j_iota = jax.lax.broadcasted_iota(jnp.int32, (128, 128), 0)
    e_iota = jax.lax.broadcasted_iota(jnp.int32, (128, 128), 1)
    ranks = []
    for t in range(tiles):
        ce = jnp.broadcast_to(choice[:, t * 128 : (t + 1) * 128], (128, 128))
        cnt = jnp.zeros((8, 128), jnp.int32)
        for b in range(tiles):
            cj = col[b * 128 : (b + 1) * 128, :]
            if b < t:
                before = cj >= ce
            elif b > t:
                before = cj > ce
            else:
                before = (cj > ce) | ((cj == ce) & (j_iota < e_iota))
            cnt = cnt + jnp.sum(before.astype(jnp.int32).reshape(16, 8, 128), axis=0)
        ranks.append(jnp.sum(cnt, axis=0, keepdims=True))
    rank = jnp.concatenate(ranks, axis=1)
    slot = jax.lax.broadcasted_iota(jnp.int32, (k, experts), 0)
    hit = jnp.broadcast_to(rank, (k, experts)) == slot
    expert = jax.lax.broadcasted_iota(jnp.int32, (k, experts), 1)
    ids_c = jnp.sum(jnp.where(hit, expert, 0), axis=1, keepdims=True)
    w_c = jnp.sum(
        jnp.where(hit, jnp.broadcast_to(scores, (k, experts)), 0.0),
        axis=1, keepdims=True,
    )
    ids = jnp.transpose(jnp.broadcast_to(ids_c, (k, 128)))[0:1, 0:k]
    weights = jnp.transpose(jnp.broadcast_to(w_c, (k, 128)))[0:1, 0:k]
    return weights, ids


def _kernel(logits_ref, bias_ref, w_ref, ids_ref):
    logits = logits_ref[...]
    scores = (
        (1.0 / (1.0 + jnp.exp(-logits.astype(jnp.float32))))
        .astype(logits.dtype)
        .astype(jnp.float32)
    )
    choice = scores + bias_ref[...].reshape(1, -1).astype(jnp.float32)
    tokens, experts = choice.shape
    k = w_ref.shape[1]
    if tokens == 1 and experts % 128 == 0:
        weights, ids = _one_token(choice, scores, k)
    else:
        lane = jnp.broadcast_to(jnp.arange(experts, dtype=jnp.int32)[None, :], choice.shape)
        slot = jnp.broadcast_to(jnp.arange(k, dtype=jnp.int32)[None, :], (tokens, k))
        select = _pipelined if tokens <= 16 else _serial
        weights, ids = select(choice, scores, lane, slot, k)

    weights = weights / (jnp.sum(weights, axis=-1, keepdims=True) + 1e-20)
    w_ref[...] = weights * 2.5
    ids_ref[...] = ids


def run(logits, bias):
    tokens, experts = logits.shape
    k = {896: 16, 288: 8}[experts]
    shape = (tokens, k)

    def full(dims):
        return pl.BlockSpec(dims, lambda i: (0,) * len(dims))

    options = {} if jax.default_backend() == "tpu" else {"interpret": pltpu.InterpretParams()}
    return pl.pallas_call(
        _kernel,
        out_shape=(
            jax.ShapeDtypeStruct(shape, jnp.float32),
            jax.ShapeDtypeStruct(shape, jnp.int32),
        ),
        grid=(1,),
        in_specs=[full(logits.shape), full((experts,))],
        out_specs=(full(shape), full(shape)),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=4 * 1024 * 1024,
            allow_input_fusion=[True, False],
        ),
        name=f"router_topk_{k}_of_{experts}",
        **options,
    )(logits, bias.reshape(experts).astype(jnp.float32))

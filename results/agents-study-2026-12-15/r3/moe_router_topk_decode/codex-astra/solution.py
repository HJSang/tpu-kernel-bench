"""Single-core decode router. All selection and scaling stay in one Pallas call.

Adapted in part from SGLang-TorchTPU router_topk.py (Apache-2.0),
commit 9836f74c7a, including its packed score and large-batch selection.
"""
import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _payload(scores, expert):
    # Low 16 bits are the exact BF16 sigmoid. The next 10 encode expert ID.
    bits = lax.bitcast_convert_type(scores, jnp.int32) >> 16
    return expert * 65536 + (bits & 0xffff)


def _unpack(packed):
    scores = lax.bitcast_convert_type((packed & 0xffff) << 16, jnp.float32)
    return scores, (packed >> 16) & 1023


def _single(choice, key):
    """Rank within each lane tile, then rank just the seven shortlists."""
    k = 16
    size = 128
    square = (size, size)
    row = lax.broadcasted_iota(jnp.int32, square, 0)
    col = lax.broadcasted_iota(jnp.int32, square, 1)
    earlier = row < col
    slots = lax.broadcasted_iota(jnp.int32, (k, size), 0)
    vertical = jnp.broadcast_to(choice, (8, 896)).T[:, :1]
    values, labels = [], []
    for start in range(0, 896, size):
        tile = slice(start, start + size)
        x = choice[:, tile]
        y = vertical[tile, :]
        precedes = (y > x) | ((y == x) & earlier)
        # Add whole vectors first, then reduce the eight sublanes.
        partial = jnp.sum(precedes.astype(jnp.int32).reshape(16, 8, size), axis=0)
        rank = jnp.sum(partial, axis=0, keepdims=True)
        take = rank == slots
        winners = jnp.sum(jnp.where(take, x, 0.0), axis=1, keepdims=True)
        payload = jnp.sum(jnp.where(take, key[:, tile], 0), axis=1, keepdims=True)
        values.append(jnp.broadcast_to(winners, (k, size)))
        labels.append(jnp.broadcast_to(payload, (k, size)))

    # A local rank >= k cannot win globally. Shortlists are in tile order,
    # then local rank order, so ties still favor the earlier position.
    values.append(jnp.full((k, size), -jnp.inf, jnp.float32))
    labels.append(jnp.zeros((k, size), jnp.int32))
    by_row = jnp.concatenate(values, axis=0)
    by_col = by_row.T
    precedes = (by_col > by_row) | ((by_col == by_row) & (col < row))
    rank = jnp.sum(precedes.astype(jnp.int32), axis=1, keepdims=True)
    packed = jnp.where(rank == col, jnp.concatenate(labels, axis=0), 0)
    return _unpack(jnp.sum(packed, axis=0, keepdims=True)[:, :k])


def _pipelined(choice, key, col, k):
    """Overlap discovery of distinct choice levels with draining their ties."""
    empty = jnp.int32(0x7fffffff)
    pending = jnp.full_like(key, empty)
    result = jnp.zeros_like(col)
    level = jnp.max(choice, axis=1, keepdims=True)
    for r in range(k):
        # The next level depends only on this level, never on the winner.
        # Once all levels are exhausted, -inf matches no original choice.
        if r + 1 < k:
            below = jnp.where(choice < level, choice, -jnp.inf)
            next_level = jnp.max(below, axis=1, keepdims=True)

        # Bits 26..29 order entire groups of tied candidates. At least r+1
        # experts have been admitted by now, even if every level is unique.
        pending = jnp.where(choice == level, key + (r << 26), pending)
        best = jnp.min(pending, axis=1, keepdims=True)
        result = jnp.where(col == r, best, result)
        if r + 1 < k:
            pending = jnp.where(pending == best, empty, pending)
            level = next_level
    return _unpack(result)


def _large(choice, scores, lane, col, k):
    # Shipped argmax-and-mask path. With 64 rows the independent reductions
    # already provide substantial parallelism, and no queue is needed.
    ids = jnp.zeros_like(col)
    weights = jnp.zeros(col.shape, jnp.float32)
    neg = jnp.float32(-jnp.inf)
    key = _payload(scores, lane)
    no_key = jnp.int32(choice.shape[1] * 65536)
    for r in range(k):
        m = jnp.max(choice, axis=-1, keepdims=True)
        best = jnp.min(jnp.where(choice == m, key, no_key), axis=-1, keepdims=True)
        idx = best >> 16
        w = lax.bitcast_convert_type((best & 0xffff) << 16, jnp.float32)
        ids = jnp.where(col == r, idx, ids)
        weights = jnp.where(col == r, w, weights)
        choice = jnp.where(lane == idx, neg, choice)
    return weights, ids


def _kernel(logits_ref, bias_ref, weights_ref, ids_ref):
    tokens, experts = logits_ref.shape
    k = weights_ref.shape[1]
    logits = logits_ref[...]
    scores = 1.0 / (1.0 + jnp.exp(-logits.astype(jnp.float32)))
    scores = scores.astype(logits.dtype).astype(jnp.float32)
    choice = scores + bias_ref[...].reshape(1, -1)
    lane = jnp.broadcast_to(jnp.arange(experts, dtype=jnp.int32)[None, :], choice.shape)
    col = jnp.broadcast_to(jnp.arange(k, dtype=jnp.int32)[None, :], (tokens, k))
    if tokens == 1 and experts == 896:
        weights, ids = _single(choice, _payload(scores, lane))
    elif tokens <= 16:
        weights, ids = _pipelined(choice, _payload(scores, lane), col, k)
    else:
        weights, ids = _large(choice, scores, lane, col, k)
    weights = weights / (jnp.sum(weights, axis=-1, keepdims=True) + 1e-20)
    weights_ref[...] = weights * 2.5
    ids_ref[...] = ids


def run(logits, bias):
    tokens, experts = logits.shape
    k = {896: 16, 288: 8}[experts]
    shape = (tokens, k)

    def full(dims):
        return pl.BlockSpec(dims, lambda i: (0,) * len(dims))

    return pl.pallas_call(
        _kernel,
        grid=(1,),
        in_specs=[full(logits.shape), full(bias.shape)],
        out_specs=(full(shape), full(shape)),
        out_shape=(jax.ShapeDtypeStruct(shape, jnp.float32),
                   jax.ShapeDtypeStruct(shape, jnp.int32)),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=4 * 1024 * 1024, allow_input_fusion=[True, False]
        ),
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else False,
        name=f"router_topk_{k}_of_{experts}",
    )(logits, bias)

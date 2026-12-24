"""Float32 grouped routing with one 128-token tile per TPU program."""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


_TILE = 128


def _column_max(x):
    return jnp.max(x, axis=0, keepdims=True)


def _top_two_sum(x):
    first = _column_max(x)
    winners = x == first
    other = _column_max(jnp.where(winners, -jnp.inf, x))
    count = jnp.sum(winners.astype(jnp.float32), axis=0, keepdims=True)
    return first + jnp.where(count > 1, first, other)


def _eligible_choices(choice):
    # Each group occupies four full vector registers. Rank the eight group
    # scores by counting the other groups that precede each one.
    groups = [choice[i:i + 32, :] for i in range(0, 256, 32)]
    sums = [_top_two_sum(x) for x in groups]
    masked = []
    for i, x in enumerate(groups):
        ahead = [(s >= sums[i] if j < i else s > sums[i]).astype(jnp.float32)
                 for j, s in enumerate(sums) if j != i]
        rank = sum(ahead)
        masked.append(jnp.where(rank < 4, x, -jnp.inf))
    return jnp.concatenate(masked, axis=0)


def _route(logits_ref, bias_ref, ids_ref, weights_ref):
    scores = jax.nn.sigmoid(logits_ref[...])
    # Transpose the two 128x128 halves together. Each lane now works
    # independently on one token, with aligned slices for the eight groups.
    choice = (scores + bias_ref[...]).T
    scores = scores.T
    remaining = _eligible_choices(choice)

    # Float32 reductions can represent all expert indices exactly.
    index = jax.lax.broadcasted_iota(jnp.int32, choice.shape, 0).astype(jnp.float32)
    slots = jax.lax.broadcasted_iota(jnp.int32, (8, _TILE), 0)
    ids = jnp.zeros((8, _TILE), jnp.float32)
    weights = jnp.zeros_like(ids)
    for k in range(8):
        best = _column_max(remaining)
        # Among equal maxima take the smallest expert ID, and remove it only.
        winner = jnp.min(jnp.where(remaining == best, index, 256.0),
                         axis=0, keepdims=True)
        selected = index == winner
        remaining = jnp.where(selected, -jnp.inf, remaining)
        weight = _column_max(jnp.where(selected, scores, 0.0))
        ids = jnp.where(slots == k, winner, ids)
        weights = jnp.where(slots == k, weight, weights)

    denom = jnp.sum(weights, axis=0, keepdims=True) + 1e-20
    ids_ref[...] = ids.astype(jnp.int32)
    weights_ref[...] = (weights / denom) * 2.5


def run(logits, e_score_correction_bias):
    tokens = logits.shape[0]
    blocks = (tokens + _TILE - 1) // _TILE
    padded = blocks * _TILE
    if padded != tokens:
        logits = jnp.pad(logits, ((0, padded - tokens), (0, 0)))

    out_spec = pl.BlockSpec((8, _TILE), lambda i: (i, 0))
    options = {} if jax.default_backend() == "tpu" else dict(interpret=pltpu.InterpretParams())
    ids, weights = pl.pallas_call(
        _route,
        grid=(blocks,),
        in_specs=(
            pl.BlockSpec((_TILE, 256), lambda i: (i, 0)),
            pl.BlockSpec((1, 256), lambda i: (0, 0)),
        ),
        out_specs=(out_spec, out_spec),
        out_shape=(
            jax.ShapeDtypeStruct((blocks * 8, _TILE), jnp.int32),
            jax.ShapeDtypeStruct((blocks * 8, _TILE), jnp.float32),
        ),
        **options,
    )(logits, e_score_correction_bias[None, :])

    def restore(x):
        return x.reshape(blocks, 8, _TILE).swapaxes(1, 2).reshape(padded, 8)[:tokens]

    return restore(ids), restore(weights)

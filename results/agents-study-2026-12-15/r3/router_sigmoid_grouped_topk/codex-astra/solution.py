"""Grouped DeepSeek routing, with one token per TPU vector lane."""

import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


_TILE = 128


def _row_numbers(n):
    # Small integers are exact in f32. This keeps the reductions all f32.
    return lax.broadcasted_iota(jnp.int32, (n, _TILE), 0).astype(jnp.float32)


def _winner(x, rows):
    best = jnp.max(x, axis=0, keepdims=True)
    first = -jnp.max(jnp.where(x == best, -rows, -jnp.inf), axis=0, keepdims=True)
    return best, first


def _group_score(group, rows):
    best, first = _winner(group, rows)
    rest = jnp.where(rows == first, -jnp.inf, group)
    return best + jnp.max(rest, axis=0, keepdims=True)


def _eligible(choice):
    groups = jnp.split(choice, 8, axis=0)
    rows = _row_numbers(32)
    scores = [_group_score(g, rows) for g in groups]

    # Each pair contributes one loss to the lower-scoring group. On a tie
    # the later group loses. The four winners have fewer than four losses.
    ranks = [0.0] * 8
    for i in range(8):
        for j in range(i + 1, 8):
            later_wins = scores[j] > scores[i]
            ranks[i] = ranks[i] + jnp.where(later_wins, 1.0, 0.0)
            ranks[j] = ranks[j] + jnp.where(later_wins, 0.0, 1.0)

    return jnp.concatenate([
        jnp.where(jnp.broadcast_to(r, g.shape) < 4, g, -jnp.inf)
        for r, g in zip(ranks, groups)
    ], axis=0)


def _router(logits_ref, bias_ref, ids_ref, weights_ref):
    scores = jax.nn.sigmoid(logits_ref[...])
    choice = (scores + bias_ref[...]).T
    scores = scores.T
    remaining = _eligible(choice)

    rows = _row_numbers(256)
    # Assemble both outputs in native 8 x 128 tiles, one sublane per rank.
    slots = lax.broadcasted_iota(jnp.int32, (8, _TILE), 0)
    ids = jnp.zeros((8, _TILE), jnp.float32)
    weights = jnp.zeros_like(ids)
    for k in range(8):
        _, index = _winner(remaining, rows)
        take = rows == index
        # Exactly one score survives per column, including for tied choices.
        weight = jnp.max(jnp.where(take, scores, 0.0), axis=0, keepdims=True)
        ids = jnp.where(slots == k, index, ids)
        weights = jnp.where(slots == k, weight, weights)
        remaining = jnp.where(take, -jnp.inf, remaining)

    ids_ref[...] = ids.astype(jnp.int32)
    denom = weights.sum(axis=0, keepdims=True) + 1e-20
    weights_ref[...] = 2.5 * (weights / denom)


def run(logits, e_score_correction_bias):
    tokens = logits.shape[0]
    blocks = pl.cdiv(tokens, _TILE)
    padded = blocks * _TILE
    if padded != tokens:
        logits = jnp.pad(logits, ((0, padded - tokens), (0, 0)))
    out_spec = pl.BlockSpec((8, _TILE), lambda b: (0, b))
    out_shape = (8, padded)
    ids, weights = pl.pallas_call(
        _router,
        grid=(blocks,),
        in_specs=(
            pl.BlockSpec((_TILE, 256), lambda b: (b, 0)),
            pl.BlockSpec((1, 256), lambda b: (0, 0)),
        ),
        out_specs=(out_spec, out_spec),
        out_shape=(
            jax.ShapeDtypeStruct(out_shape, jnp.int32),
            jax.ShapeDtypeStruct(out_shape, jnp.float32),
        ),
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else False,
    )(logits, e_score_correction_bias[None, :])
    return ids[:, :tokens].T, weights[:, :tokens].T

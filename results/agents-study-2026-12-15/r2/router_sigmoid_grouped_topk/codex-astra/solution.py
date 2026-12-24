"""Fused grouped routing for 256 experts on TPU."""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


_TILE = 128


def _maximum(x):
    return jnp.max(x, axis=0, keepdims=True)


def _winner(values, neg_index):
    # A second reduction on exact matches breaks ties without perturbing scores.
    best = _maximum(values)
    winner = _maximum(jnp.where(values == best, neg_index, -256.0))
    return best, winner


def _group_masked(choice, neg_index):
    chunks = [choice[g:g + 32, :] for g in range(0, 256, 32)]
    local = neg_index[:32, :]
    group_scores = []
    for chunk in chunks:
        best, index = _winner(chunk, local)
        second = _maximum(jnp.where(local == index, -jnp.inf, chunk))
        group_scores.append(best + second)

    # Start in group order. Each strict inversion changes both ranks by one.
    ranks = list(range(8))
    for i in range(8):
        for j in range(i + 1, 8):
            inversion = jnp.where(group_scores[j] > group_scores[i], 1, 0)
            ranks[i] = ranks[i] + inversion
            ranks[j] = ranks[j] - inversion
    masked = []
    for rank, chunk in zip(ranks, chunks):
        keep = jnp.broadcast_to(rank, chunk.shape) < 4
        masked.append(jnp.where(keep, chunk, -jnp.inf))
    return jnp.concatenate(masked, axis=0)


def _route(logits_ref, bias_ref, ids_ref, weights_ref):
    # Turn tokens into independent lanes. Each group occupies four 8x128 tiles.
    scores = jax.nn.sigmoid(logits_ref[...])
    choice = (scores + bias_ref[...]).T
    unbiased = scores.T
    expert_ids = jax.lax.broadcasted_iota(jnp.int32, choice.shape, 0)
    neg_index = -expert_ids.astype(jnp.float32)
    remaining = _group_masked(choice, neg_index)

    slots = jax.lax.broadcasted_iota(jnp.int32, (8, _TILE), 0)
    ids = jnp.zeros_like(slots)
    weights = jnp.zeros(slots.shape, dtype=jnp.float32)
    for i in range(8):
        _, index = _winner(remaining, neg_index)
        selected = neg_index == index
        # Exactly one nonnegative sigmoid score survives in each column.
        value = _maximum(jnp.where(selected, unbiased, 0.0))
        ids = jnp.where(slots == i, (-index).astype(jnp.int32), ids)
        weights = jnp.where(slots == i, value, weights)
        remaining = jnp.where(selected, -jnp.inf, remaining)

    total = jnp.sum(weights, axis=0, keepdims=True) + 1e-20
    ids_ref[...] = ids
    weights_ref[...] = (weights / total) * 2.5


def run(logits, e_score_correction_bias):
    tokens = logits.shape[0]
    tiles = (tokens + _TILE - 1) // _TILE
    padded = tiles * _TILE
    if tokens != padded:
        logits = jnp.pad(logits, ((0, padded - tokens), (0, 0)))
    output = pl.BlockSpec((8, _TILE), lambda t: (0, t))
    ids, weights = pl.pallas_call(
        _route,
        out_shape=(jax.ShapeDtypeStruct((8, padded), jnp.int32),
                   jax.ShapeDtypeStruct((8, padded), jnp.float32)),
        grid=(tiles,),
        in_specs=(pl.BlockSpec((_TILE, 256), lambda t: (t, 0)),
                  pl.BlockSpec((1, 256), lambda t: (0, 0))),
        out_specs=(output, output),
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else False,
    )(logits, e_score_correction_bias[None, :])
    return ids[:, :tokens].T, weights[:, :tokens].T

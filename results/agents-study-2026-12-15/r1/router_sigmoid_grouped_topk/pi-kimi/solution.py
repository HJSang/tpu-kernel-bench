import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _router_kernel(logits_ref, bias_ref, ids_ref, weights_ref):
    logits = logits_ref[...]
    scores = jax.nn.sigmoid(logits)
    choice = scores + bias_ref[...][None, :]

    # The two largest experts in each of the eight 32-expert groups.
    grouped = choice.reshape((choice.shape[0], 8, 32))
    first = jnp.argmax(grouped, axis=-1)
    first_hit = jnp.arange(32, dtype=jnp.int32)[None, None, :] == first[:, :, None]
    remaining_group = jnp.where(first_hit, -jnp.inf, grouped)
    group_scores = jnp.max(grouped, axis=-1) + jnp.max(remaining_group, axis=-1)

    # Select four groups. argmax, like the required stable ordering, breaks ties
    # in favor of the lowest group index.
    group_chosen = jnp.zeros((choice.shape[0], 8), dtype=jnp.bool_)
    group_numbers = jnp.arange(8, dtype=jnp.int32)[None, :]
    remaining_scores = group_scores
    for _ in range(4):
        group_id = jnp.argmax(remaining_scores, axis=-1)
        hit = group_numbers == group_id[:, None]
        group_chosen = group_chosen | hit
        remaining_scores = jnp.where(hit, -jnp.inf, remaining_scores)

    eligible = jnp.broadcast_to(group_chosen[:, :, None], grouped.shape).reshape(choice.shape)
    remaining = jnp.where(eligible, choice, -jnp.inf)

    # Select the eight experts in descending biased-score order. Reducing the
    # one-hot selection against scores also gathers their unbiased weights.
    expert_numbers = jnp.arange(256, dtype=jnp.int32)[None, :]
    selected_ids = []
    selected_scores = []
    for _ in range(8):
        expert_id = jnp.argmax(remaining, axis=-1)
        hit = expert_numbers == expert_id[:, None]
        selected_ids.append(expert_id)
        selected_scores.append(jnp.sum(jnp.where(hit, scores, 0.0), axis=-1))
        remaining = jnp.where(hit, -jnp.inf, remaining)

    ids = jnp.stack(selected_ids, axis=1).astype(jnp.int32)
    weights = jnp.stack(selected_scores, axis=1)
    weights = weights / (jnp.sum(weights, axis=-1, keepdims=True) + 1e-20)
    weights = 2.5 * weights
    ids_ref[...] = ids
    weights_ref[...] = weights


def _small_router(logits, e_score_correction_bias):
    tokens = logits.shape[0]
    scores = jax.nn.sigmoid(logits)
    choice = scores + e_score_correction_bias
    grouped = choice.reshape(tokens, 8, 32)
    top_two = jax.lax.top_k(grouped, 2)[0]
    group_scores = top_two.sum(axis=-1, dtype=jnp.float32)
    group_ids = jax.lax.top_k(group_scores, 4)[1]
    group_mask = jnp.zeros_like(group_scores, dtype=jnp.bool_)
    group_mask = group_mask.at[jnp.arange(tokens)[:, None], group_ids].set(True)
    eligible = jnp.broadcast_to(group_mask[:, :, None], (tokens, 8, 32)).reshape(tokens, 256)
    masked = jnp.where(eligible, choice, -jnp.inf)
    ids = jax.lax.top_k(masked, 8)[1]
    weights = jnp.take_along_axis(scores, ids, axis=-1)
    weights = weights / (weights.sum(axis=-1, keepdims=True, dtype=jnp.float32) + 1e-20)
    return ids.astype(jnp.int32), (2.5 * weights).astype(jnp.float32)


def run(logits, e_score_correction_bias):
    tokens = logits.shape[0]
    if tokens == 64:
        return _small_router(logits, e_score_correction_bias)
    rows = 32
    grid = ((tokens + rows - 1) // rows,)
    block = pl.BlockSpec((rows, 256), lambda i: (i, 0))
    out_block = pl.BlockSpec((rows, 8), lambda i: (i, 0))
    bias_block = pl.BlockSpec((256,), lambda i: (0,))
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        _router_kernel,
        grid=grid,
        in_specs=[block, bias_block],
        out_specs=[out_block, out_block],
        out_shape=(
            jax.ShapeDtypeStruct((tokens, 8), jnp.int32),
            jax.ShapeDtypeStruct((tokens, 8), jnp.float32),
        ),
        **kwargs,
    )(logits, e_score_correction_bias)

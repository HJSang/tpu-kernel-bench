import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _router_kernel(logits_ref, bias_ref, ids_ref, weights_ref):
    logits = logits_ref[...]
    bias = bias_ref[...]
    scores = jax.nn.sigmoid(logits)
    choice = scores + bias[None, :]
    rows = choice.shape[0]

    grouped = choice.reshape(rows, 8, 32)
    expert_numbers = jnp.arange(32, dtype=jnp.int32)
    first = jnp.argmax(grouped, axis=-1)
    first_value = jnp.max(grouped, axis=-1)
    second = jnp.max(jnp.where(
        expert_numbers[None, None, :] == first[:, :, None], -jnp.inf, grouped
    ), axis=-1)
    group_scores = first_value + second

    chosen_groups = jnp.zeros((rows, 8), dtype=jnp.bool_)
    group_numbers = jnp.arange(8, dtype=jnp.int32)
    for _ in range(4):
        group = jnp.argmax(jnp.where(chosen_groups, -jnp.inf, group_scores), axis=-1)
        chosen_groups |= group_numbers[None, :] == group[:, None]

    eligible = jnp.broadcast_to(chosen_groups[:, :, None], (rows, 8, 32)).reshape(rows, 256)
    remaining = jnp.where(eligible, choice, -jnp.inf)
    all_experts = jnp.arange(256, dtype=jnp.int32)
    selected_ids = []
    selected_weights = []
    for k in range(8):
        expert = jnp.argmax(remaining, axis=-1).astype(jnp.int32)
        weight = jnp.take_along_axis(scores, expert[:, None], axis=-1)[:, 0]
        selected_ids.append(expert)
        selected_weights.append(weight)
        remaining = jnp.where(all_experts[None, :] == expert[:, None], -jnp.inf, remaining)

    ids = jnp.stack(selected_ids, axis=-1)
    weights = jnp.stack(selected_weights, axis=-1)
    weights = 2.5 * weights / (jnp.sum(weights, axis=-1, keepdims=True) + 1e-20)
    ids_ref[...] = ids
    weights_ref[...] = weights


def run(logits, e_score_correction_bias):
    tokens = logits.shape[0]
    rows = 64
    grid = ((tokens + rows - 1) // rows,)
    ids_all, weights_all = pl.pallas_call(
        _router_kernel,
        grid=grid,
        in_specs=[
            pl.BlockSpec((rows, 256), lambda i: (i, 0)),
            pl.BlockSpec((256,), lambda i: 0),
        ],
        out_specs=[
            pl.BlockSpec((rows, 8), lambda i: (i, 0)),
            pl.BlockSpec((rows, 8), lambda i: (i, 0)),
        ],
        out_shape=[
            jax.ShapeDtypeStruct((tokens, 8), jnp.int32),
            jax.ShapeDtypeStruct((tokens, 8), jnp.float32),
        ],
        interpret=None if jax.default_backend() == "tpu" else pltpu.InterpretParams(),
    )(logits, e_score_correction_bias)
    return ids_all, weights_all

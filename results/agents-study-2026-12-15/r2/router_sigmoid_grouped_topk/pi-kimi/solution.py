import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _argmax_indices(x, k):
    """Stable descending indices, without computing unused maximum values."""
    iota = jnp.arange(x.shape[-1], dtype=jnp.int32)
    indices = []
    current = x
    for _ in range(k):
        index = jax.lax.argmax(current, axis=current.ndim - 1, index_dtype=jnp.int32)
        indices.append(index)
        current = jnp.where(iota == index[..., None], -jnp.inf, current)
    return jnp.stack(indices, axis=-1)


def _router_kernel(logits_ref, bias_ref, ids_ref, weights_ref):
    logits = logits_ref[...]
    bias = bias_ref[...]
    scores = jax.nn.sigmoid(logits)
    choice = scores + bias[None, :]

    grouped = choice.reshape(choice.shape[0], 8, 32)
    group_iota = jnp.arange(32, dtype=jnp.int32)
    first_index = jax.lax.argmax(grouped, axis=2, index_dtype=jnp.int32)
    first = jnp.take_along_axis(grouped, first_index[..., None], axis=2)[..., 0]
    second_input = jnp.where(
        group_iota == first_index[..., None], -jnp.inf, grouped
    )
    second = jnp.max(second_input, axis=-1)
    group_scores = first + second

    group_ids = _argmax_indices(group_scores, 4)
    groups = jnp.arange(8, dtype=jnp.int32)
    group_mask = jnp.any(group_ids[:, :, None] == groups[None, None, :], axis=1)
    eligible = jnp.broadcast_to(group_mask[:, :, None], grouped.shape)
    masked = jnp.where(eligible.reshape(choice.shape), choice, -jnp.inf)

    ids = _argmax_indices(masked, 8)
    weights = jnp.take_along_axis(scores, ids, axis=1)
    weights = weights / (jnp.sum(weights, axis=-1, keepdims=True, dtype=jnp.float32) + 1e-20)
    ids_ref[...] = ids
    weights_ref[...] = 2.5 * weights


def run(logits, e_score_correction_bias):
    tokens = logits.shape[0]
    rows = 8
    shape = jax.ShapeDtypeStruct((tokens, 8), jnp.int32)
    weight_shape = jax.ShapeDtypeStruct((tokens, 8), jnp.float32)
    return pl.pallas_call(
        _router_kernel,
        out_shape=(shape, weight_shape),
        grid=((tokens + rows - 1) // rows,),
        in_specs=(
            pl.BlockSpec((rows, 256), lambda i: (i, 0)),
            pl.BlockSpec((256,), lambda i: (0,)),
        ),
        out_specs=(
            pl.BlockSpec((rows, 8), lambda i: (i, 0)),
            pl.BlockSpec((rows, 8), lambda i: (i, 0)),
        ),
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else False,
    )(logits, e_score_correction_bias)

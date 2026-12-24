"""Grouped sliding attention with a 128-entry softmax and a learned sink."""

import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


WINDOW = 128
GROUP = 8
QUERIES = WINDOW * GROUP


def _attention(q_ref, k_ref, v_ref, sink_ref, out_ref):
    # One column per (token, query head). All columns share the same K and V.
    q = q_ref[...].reshape(QUERIES, q_ref.shape[-1])
    dots = lax.dot_general(
        k_ref[...], q, (((1,), (1,)), ((), ())),
        preferred_element_type=jnp.float32,
    )

    # For local query position i and key offset j, exactly one of the
    # two keys at offset j is in the window. The other is 128 tokens away.
    shape = (WINDOW, QUERIES)
    key = lax.broadcasted_iota(jnp.int32, shape, 0)
    query = lax.broadcasted_iota(jnp.int32, shape, 1) >> 3
    current = key <= query
    previous_dots = jnp.where(pl.program_id(1) == 0, -jnp.inf, dots[:WINDOW])
    selected = jnp.where(current, dots[WINDOW:], previous_dots)
    scores = selected.astype(jnp.bfloat16).astype(jnp.float32) * 0.125

    # Each 128-lane column tile has the same interleaved head order.
    sink = jnp.concatenate([sink_ref[:1, :]] * (QUERIES // 128), axis=1)
    peak = jnp.maximum(jnp.max(scores, axis=0, keepdims=True), sink)
    weights = jnp.exp(scores - peak)
    total = weights.sum(axis=0, keepdims=True) + jnp.exp(sink - peak)
    # The maximum contributes one, so the denominator is in [1, 129].
    probs = weights * pltpu.reciprocal(total, full_range=False)

    # Split the probabilities back into previous/current blocks for P.T @ V.
    pair = jnp.concatenate(
        (jnp.where(current, 0.0, probs), jnp.where(current, probs, 0.0)),
        axis=0,
    ).astype(jnp.bfloat16)
    out = lax.dot_general(
        pair, v_ref[...], (((0,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
    )
    out_ref[...] = out.astype(jnp.bfloat16).reshape(q_ref.shape)


def run(q, k, v, sinks):
    batch, tokens, _, dim = q.shape
    groups = k.shape[2]
    tail = -tokens % WINDOW
    if tail:
        q = jnp.pad(q, ((0, 0), (0, tail), (0, 0), (0, 0)))

    def prepare_kv(x):
        return jnp.pad(
            x.transpose(0, 2, 1, 3), ((0, 0), (0, 0), (WINDOW, tail), (0, 0))
        )

    # Replicate each group's sink values into one float32 vector tile.
    sink_rows = jnp.tile(
        sinks.astype(jnp.float32).reshape(groups, 1, GROUP), (1, 8, 128 // GROUP)
    )
    q_spec = pl.BlockSpec((None, WINDOW, GROUP, dim), lambda b, t, h: (b, t, h, 0))
    kv_spec = pl.BlockSpec(
        (None, None, pl.Element(2 * WINDOW), pl.Element(dim)),
        lambda b, t, h: (b, h, t * WINDOW, 0),
    )
    sink_spec = pl.BlockSpec((None, 8, 128), lambda b, t, h: (h, 0, 0))
    settings = {}
    if jax.default_backend() != "tpu":
        settings = dict(interpret=pltpu.InterpretParams())
    result = pl.pallas_call(
        _attention,
        out_shape=jax.ShapeDtypeStruct(q.shape, q.dtype),
        grid=(batch, q.shape[1] // WINDOW, groups),
        in_specs=(q_spec, kv_spec, kv_spec, sink_spec),
        out_specs=q_spec,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "parallel"),
            fuse_transposed_lhs_in_matmul=True,
        ),
        **settings,
    )(q, prepare_kv(k), prepare_kv(v), sink_rows)
    return result[:, :tokens]

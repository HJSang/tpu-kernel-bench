"""Sliding GQA with a denominator-only sink, for 64-dimensional heads."""

import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp


WINDOW = 128
GROUP = 8
HEADS = 4


def _attention(q_ref, k0_ref, k1_ref, v0_ref, v1_ref, sinks_ref, out_ref):
    # Each half of the columns covers one head's queries. For query i,
    # positions 0..i come from this window, i+1..127 from its predecessor.
    shape = (WINDOW, 2 * WINDOW)
    key = lax.broadcasted_iota(jnp.int32, shape, 0)
    col = lax.broadcasted_iota(jnp.int32, shape, 1)
    current = key <= (col & (WINDOW - 1))
    first = pl.program_id(2) == 0

    keys = jnp.concatenate((k0_ref[...], k1_ref[...]), axis=1)
    values = jnp.concatenate((v0_ref[...], v1_ref[...]), axis=1)
    for h in range(0, HEADS, 2):
        q = jnp.concatenate((q_ref[h], q_ref[h + 1]), axis=1)
        # Compute K^T Q with tokens on the minor axis in both operands.
        scores = lax.dot_general(
            keys, q, (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32
        )
        prev = jnp.where(first, -jnp.inf, scores[:WINDOW])
        x = jnp.where(current, scores[WINDOW:], prev)
        x = x.astype(jnp.bfloat16).astype(jnp.float32) * 0.125

        sink = sinks_ref[h // 2, :1, :]
        maximum = jnp.maximum(jnp.max(x, axis=0, keepdims=True), sink)
        e = jnp.exp(x - maximum)
        total = jnp.sum(e, axis=0, keepdims=True) + jnp.exp(sink - maximum)
        p = e * pltpu.reciprocal(total, full_range=False)

        # Restore the two triangles in key order for a single V P.
        probs = jnp.concatenate((jnp.where(current, 0., p),
                                 jnp.where(current, p, 0.)), axis=0)
        out = lax.dot(values, probs.astype(jnp.bfloat16),
                      preferred_element_type=jnp.float32).astype(jnp.bfloat16)
        out_ref[h] = out[:, :WINDOW]
        out_ref[h + 1] = out[:, WINDOW:]


def run(q, k, v, sinks):
    batch, tokens, heads, dim = q.shape
    windows = pl.cdiv(tokens, WINDOW)
    tail = windows * WINDOW - tokens

    def prepare(x):
        # Expose the TPU's token-minor layout as plain row-major blocks.
        x = x.transpose(0, 2, 3, 1)
        if tail:
            x = jnp.pad(x, ((0, 0), (0, 0), (0, 0), (0, tail)))
        return x

    q, k, v = prepare(q), prepare(k), prepare(v)
    sinks = sinks.astype(jnp.float32).reshape(heads // 2, 1, 2, 1)
    sinks = jnp.broadcast_to(sinks, (heads // 2, 8, 2, WINDOW))
    sinks = sinks.reshape(heads // 2, 8, 2 * WINDOW)

    q_spec = pl.BlockSpec(
        (None, HEADS, dim, WINDOW),
        lambda b, g, w, i: (b, g * (GROUP // HEADS) + i, 0, w),
    )
    kv_shape = (None, None, dim, WINDOW)
    prev = pl.BlockSpec(kv_shape, lambda b, g, w, i: (b, g, 0, jnp.maximum(w - 1, 0)))
    curr = pl.BlockSpec(kv_shape, lambda b, g, w, i: (b, g, 0, w))
    sink_spec = pl.BlockSpec(
        (HEADS // 2, 8, 2 * WINDOW),
        lambda b, g, w, i: (g * (GROUP // HEADS) + i, 0, 0),
    )
    out = pl.pallas_call(
        _attention,
        grid=(batch, k.shape[1], windows, GROUP // HEADS),
        in_specs=(q_spec, prev, curr, prev, curr, sink_spec),
        out_specs=q_spec,
        out_shape=jax.ShapeDtypeStruct(q.shape, q.dtype),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",) * 4,
            fuse_transposed_lhs_in_matmul=True,
            shape_invariant_numerics=False,
        ),
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else False,
    )(q, k, k, v, v, sinks)
    return out[:, :, :, :tokens].transpose(0, 3, 1, 2)

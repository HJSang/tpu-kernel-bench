"""Causal BF16 attention for 128-dimensional heads."""

import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _dense(q, k, v):
    scale = q.shape[-1] ** -0.5
    logits = jnp.einsum("bhqd,bhkd->bhqk", q, k, preferred_element_type=jnp.float32) * scale
    visible = jnp.tril(jnp.ones(logits.shape[-2:], bool))
    p = jax.nn.softmax(jnp.where(visible, logits, -jnp.inf), axis=-1)
    o = jnp.einsum("bhqk,bhkd->bhqd", p.astype(v.dtype), v, preferred_element_type=jnp.float32)
    return o.astype(q.dtype)


def _attention_tile(q_ref, k_ref, v_ref, out_ref):
    # Each pair of Q blocks ends in the same K/V block.
    rows, dim = q_ref.shape
    cols = 2 * rows
    qi = pl.program_id(2)
    diagonal = qi >> 1
    q = q_ref[...]

    def partial(block, *, masked):
        span = pl.ds(block * cols, cols)
        scores = lax.dot_general(
            q, k_ref[span, :], (((1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        # Scaled logits have unit variance for the contracted inputs. Use
        # zero as the common softmax shift for every block in the row.
        weights = jnp.exp(scores * (dim ** -0.5))
        if masked:
            i = lax.broadcasted_iota(jnp.int32, (rows, cols), 0)
            j = lax.broadcasted_iota(jnp.int32, (rows, cols), 1)
            weights = jnp.where(j <= i + (qi & 1) * rows, weights, 0.0)

        values = lax.dot(
            weights.astype(v_ref.dtype), v_ref[span, :],
            preferred_element_type=jnp.float32,
        )
        # Sum corresponding lanes across 128-column strips. Defer the
        # cross-lane reduction until after the last K/V block.
        sums = weights
        while sums.shape[1] > 128:
            left, right = jnp.split(sums, 2, axis=1)
            sums = left + right
        return values, sums

    def accumulate(block, state):
        acc, sums = state
        update, mass = partial(block, masked=False)
        return acc + update, sums + mass

    initial = partial(diagonal, masked=True)
    acc, sums = lax.fori_loop(0, diagonal, accumulate, initial)
    inv = 1.0 / jnp.sum(sums, axis=1, keepdims=True)
    out_ref[...] = (acc * inv).astype(out_ref.dtype)


def _tiled(q, k, v, rows):
    batch, heads, seq, dim = q.shape
    query = pl.BlockSpec((None, None, rows, dim), lambda b, h, i: (b, h, i, 0))
    # Keep all K/V for one head resident across consecutive Q blocks.
    kv = pl.BlockSpec((None, None, seq, dim), lambda b, h, i: (b, h, 0, 0))
    return pl.pallas_call(
        _attention_tile,
        out_shape=jax.ShapeDtypeStruct(q.shape, q.dtype),
        grid=(batch, heads, seq // rows),
        in_specs=(query, kv, kv),
        out_specs=query,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=(pltpu.PARALLEL, pltpu.PARALLEL, pltpu.ARBITRARY)
        ),
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else False,
    )(q, k, v)


def run(q, k, v):
    seq = q.shape[2]
    if seq >= 4096 and seq % 512 == 0:
        return _tiled(q, k, v, 256)
    if seq < 512:
        return _tiled(q, k, v, 64)
    return _dense(q, k, v)

"""Causal attention for 128-wide heads on a TPU TensorCore."""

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


def _flash(q, k, v, bq, bk):
    batch, heads, seq, d = q.shape
    scale = d ** -0.5
    queries_per_tile = bk // bq

    def kernel(q_ref, k_ref, v_ref, out_ref, max_ref, sum_ref, acc_ref):
        qi = pl.program_id(2)
        diagonal = qi // queries_per_tile
        query = q_ref[...]

        def update(j, *, masked):
            rows = pl.ds(j * bk, bk)
            scores = lax.dot_general(
                query, k_ref[rows, :], (((1,), (1,)), ((), ())),
                preferred_element_type=jnp.float32,
            ) * scale
            if masked:
                iota_q = lax.broadcasted_iota(jnp.int32, (bq, bk), 0)
                iota_k = lax.broadcasted_iota(jnp.int32, (bq, bk), 1)
                offset = (qi - diagonal * queries_per_tile) * bq
                scores = jnp.where(iota_q + offset >= iota_k, scores, -jnp.inf)

            maximum = jnp.max(scores, axis=1, keepdims=True)
            maximum = jnp.broadcast_to(maximum, (bq, 128))
            if not masked:
                old_max = max_ref[...]
                maximum = jnp.maximum(maximum, old_max)
                correction = jnp.exp(old_max - maximum)
            max_ref[...] = maximum
            weights = jnp.exp(scores - jnp.concatenate([maximum] * (bk // 128), axis=1))
            numerator = lax.dot(
                weights.astype(v_ref.dtype), v_ref[rows, :],
                preferred_element_type=jnp.float32,
            )

            # Keep one partial row sum per lane. Only reduce across lanes
            # after all the KV tiles have contributed.
            sums = weights
            while sums.shape[1] > 128:
                half = sums.shape[1] // 2
                sums = sums[:, :half] + sums[:, half:]
            if not masked:
                sums = sums + correction * sum_ref[...]
                numerator = numerator + correction * acc_ref[...]
            sum_ref[...] = sums
            acc_ref[...] = numerator

        # Start from the tile containing the query. Every row has at least
        # one visible key there. All preceding tiles are fully visible.
        update(diagonal, masked=True)

        @pl.loop(0, diagonal)
        def prefix(j):
            update(j, masked=False)

        denom = jnp.sum(sum_ref[...], axis=1, keepdims=True)
        out_ref[...] = (acc_ref[...] * (1.0 / denom)).astype(out_ref.dtype)

    query_spec = pl.BlockSpec((None, None, bq, d), lambda b, h, i: (b, h, i, 0))
    # The KV window stays fixed for all query blocks of the same head.
    kv_spec = pl.BlockSpec((None, None, seq, d), lambda b, h, i: (b, h, 0, 0))
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct(q.shape, q.dtype),
        grid=(batch, heads, seq // bq),
        in_specs=(query_spec, kv_spec, kv_spec),
        out_specs=query_spec,
        scratch_shapes=(
            pltpu.VMEM((bq, 128), jnp.float32),
            pltpu.VMEM((bq, 128), jnp.float32),
            pltpu.VMEM((bq, d), jnp.float32),
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "parallel"),
        ),
        interpret=False if jax.default_backend() == "tpu" else pltpu.InterpretParams(),
        name="causal_attention",
    )(q, k, v)


def run(q, k, v):
    seq = q.shape[2]
    if seq <= 384:
        return _flash(q, k, v, 64, 128)
    if seq <= 2048 or seq % 1024:
        return _dense(q, k, v)
    return _flash(q, k, v, 256, 1024)

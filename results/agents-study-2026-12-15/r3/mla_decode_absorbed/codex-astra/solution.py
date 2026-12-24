"""Absorbed MLA with request-local attention in TPU vector memory."""

import math

import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp


_SCALE = (1.0 + 0.1 * math.log(40.0)) ** 2 / math.sqrt(192.0)
_TILE = 512
_NT = (((1,), (1,)), ((), ()))


def _project(x, weights):
    # Give XLA a batch of ordinary [batch, in] @ [in, out] projections.
    result = lax.dot_general(
        x, weights, (((2,), (1,)), ((1,), (0,))),
        preferred_element_type=jnp.float32,
    )
    return result.transpose(1, 0, 2)


def _fold_columns(x, combine):
    # Combine corresponding lanes without performing a cross-lane reduction.
    a = combine(x[:, :128], x[:, 128:256])
    b = combine(x[:, 256:384], x[:, 384:512])
    return combine(a, b)


def _attention(lengths, q, qp, cache, keys, out, scratch):
    length = lengths[pl.program_id(0)]
    n = lax.div(length + (_TILE - 1), _TILE)

    # Each program owns one request, with all heads sharing the cache.
    # Store the scores in tile order. Only the last tile can be partial.
    def score(i, maxima):
        start = i * _TILE
        rows = pl.ds(start, _TILE)
        content = lax.dot_general(
            q[...], cache[rows, :], _NT, preferred_element_type=jnp.float32
        )
        rope = lax.dot_general(
            qp[...], keys[rows, :], _NT, preferred_element_type=jnp.float32
        )
        cols = lax.broadcasted_iota(jnp.int32, content.shape, 1)
        logits = jnp.where(cols < length - start, (content + rope) * _SCALE, -jnp.inf)
        scratch[i, :, :] = logits
        return jnp.maximum(maxima, _fold_columns(logits, jnp.maximum))

    maxima = lax.fori_loop(0, n, score, jnp.full((128, 128), -jnp.inf, jnp.float32))
    shift = jnp.max(maxima, axis=1, keepdims=True)

    # Reuse the same VMEM for unnormalized weights. As in the max pass,
    # reduce across lanes just once for the whole sequence.
    def exponentiate(i, totals):
        e = jnp.exp(scratch[i, :, :] - shift)
        scratch[i, :, :] = e
        return totals + _fold_columns(e, jnp.add)

    totals = lax.fori_loop(0, n, exponentiate, jnp.zeros((128, 128), jnp.float32))
    inv_sum = 1.0 / jnp.sum(totals, axis=1, keepdims=True)

    def accumulate(i, latent):
        p = (scratch[i, :, :] * inv_sum).astype(jnp.bfloat16)
        values = cache[pl.ds(i * _TILE, _TILE), :]
        return latent + lax.dot(p, values, preferred_element_type=jnp.float32)

    out[...] = lax.fori_loop(0, n, accumulate, jnp.zeros((128, 512), jnp.float32))


def run(q_nope, q_pe, w_uk, w_uv, c_kv, k_pe, seq_lens):
    batch, capacity, width = c_kv.shape
    if capacity % _TILE:
        pad = ((0, 0), (0, -capacity % _TILE), (0, 0))
        c_kv = jnp.pad(c_kv, pad)
        k_pe = jnp.pad(k_pe, pad)
        capacity = c_kv.shape[1]

    q_abs = _project(q_nope, w_uk)

    def request(x):
        return pl.BlockSpec((None, *x.shape[1:]), lambda b, _: (b, 0, 0))

    options = {}
    if jax.default_backend() != "tpu":
        options["interpret"] = pltpu.InterpretParams()
    latent = pl.pallas_call(
        _attention,
        out_shape=jax.ShapeDtypeStruct((batch, 128, width), jnp.float32),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(batch,),
            in_specs=[request(x) for x in (q_abs, q_pe, c_kv, k_pe)],
            out_specs=request(q_abs),
            scratch_shapes=[pltpu.VMEM((capacity // _TILE, 128, _TILE), jnp.float32)],
        ),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        **options,
    )(seq_lens, q_abs, q_pe, c_kv, k_pe)
    return _project(latent, w_uv).astype(jnp.bfloat16)

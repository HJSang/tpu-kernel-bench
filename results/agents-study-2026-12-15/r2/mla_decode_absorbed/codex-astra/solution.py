"""Absorbed MLA decode. One attention program owns all heads of one request."""
import math

import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp


_SCALE = (1.0 + 0.1 * math.log(40.0)) ** 2 / math.sqrt(192.0)


def _fold_columns(x, combine):
    # Leave a partial reduction per lane. The reduction across lanes can
    # then be done just once per sequence, outside the tile loop.
    while x.shape[1] > 128:
        half = x.shape[1] // 2
        x = combine(x[:, :half], x[:, half:])
    return x


def _attention_kernel(lengths, query, cache, rope, out, scratch):
    _, heads, tile = scratch.shape
    length = lengths[pl.program_id(0)]
    steps = (length + tile - 1) // tile

    def scores(i, maxima):
        start = i * tile
        rows = pl.ds(start, tile)
        # The first 512 channels end on a lane boundary. Append the
        # rotary channels in VMEM, avoiding a new cache tensor in HBM.
        key = lax.concatenate((cache[rows, :], rope[rows, :]), dimension=1)
        logits = lax.dot_general(query[...], key, (((1,), (1,)), ((), ())),
                                 preferred_element_type=jnp.float32)
        positions = lax.broadcasted_iota(jnp.int32, (heads, tile), 1)
        x = jnp.where(positions < length - start, logits * _SCALE, -jnp.inf)
        scratch[i, :, :] = x
        return jnp.maximum(maxima, _fold_columns(x, jnp.maximum))

    maxima = lax.fori_loop(0, steps, scores, jnp.full((heads, 128), -jnp.inf, jnp.float32))
    row_max = jnp.max(maxima, axis=1, keepdims=True)

    def exponentiate(i, sums):
        weights = jnp.exp(scratch[i, :, :] - row_max)
        scratch[i, :, :] = weights
        return sums + _fold_columns(weights, lax.add)

    sums = lax.fori_loop(0, steps, exponentiate, jnp.zeros_like(maxima))
    inv_sum = 1.0 / jnp.sum(sums, axis=1, keepdims=True)

    def values(i, acc):
        p = (scratch[i, :, :] * inv_sum).astype(jnp.bfloat16)
        v = cache[pl.ds(i * tile, tile), :]
        return acc + lax.dot(p, v, preferred_element_type=jnp.float32)

    latent = lax.fori_loop(0, steps, values, jnp.zeros(out.shape, jnp.float32))
    out[...] = latent.astype(jnp.bfloat16)


def _attention(query, c_kv, k_pe, seq_lens):
    batch, capacity, width = c_kv.shape
    heads = query.shape[1]
    tile = min(1024, capacity)

    def request(x):
        return pl.BlockSpec((None, *x.shape[1:]), lambda b, lengths: (b, 0, 0))

    grid = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1,
        grid=(batch,),
        in_specs=(request(query), request(c_kv), request(k_pe)),
        out_specs=pl.BlockSpec((None, heads, width), lambda b, lengths: (b, 0, 0)),
        scratch_shapes=(pltpu.VMEM((capacity // tile, heads, tile), jnp.float32),),
    )
    options = {} if jax.default_backend() == "tpu" else dict(interpret=pltpu.InterpretParams())
    return pl.pallas_call(
        _attention_kernel,
        grid_spec=grid,
        out_shape=jax.ShapeDtypeStruct((batch, heads, width), jnp.bfloat16),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        **options,
    )(seq_lens, query, c_kv, k_pe)


def run(q_nope, q_pe, w_uk, w_uv, c_kv, k_pe, seq_lens):
    q_abs = jnp.einsum("bhd,hdl->bhl", q_nope, w_uk, preferred_element_type=jnp.float32)
    query = lax.concatenate((q_abs.astype(jnp.bfloat16), q_pe), dimension=2)
    if c_kv.shape[1] < 128:
        padding = ((0, 0), (0, 128 - c_kv.shape[1]), (0, 0))
        c_kv = jnp.pad(c_kv, padding)
        k_pe = jnp.pad(k_pe, padding)
    latent = _attention(query, c_kv, k_pe, seq_lens)
    result = jnp.einsum("bhl,hld->bhd", latent, w_uv, preferred_element_type=jnp.float32)
    return result.astype(jnp.bfloat16)

"""Grouped-query attention for a single decode step."""

import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp


BF = jnp.bfloat16
F32 = jnp.float32
SCALE = 128.0 ** -0.5
TILE = 256


def _small(q, k, v, lengths):
    batch, capacity, heads, dim = k.shape
    groups = q.shape[1] // heads
    pos = jnp.arange(capacity)[None, :]
    safe = jnp.minimum(pos, lengths[:, None] - 1)
    rows = jnp.arange(batch)[:, None]
    qg = q.reshape(batch, heads, groups, dim)
    scores = jnp.einsum('bhgd,bshd->bhgs', qg, k[rows, safe],
                        preferred_element_type=F32)
    scores = (scores.astype(BF).astype(F32) * SCALE).astype(BF)
    valid = (pos < lengths[:, None])[:, None, None, :]
    p = jax.nn.softmax(jnp.where(valid, scores.astype(F32), -jnp.inf), axis=-1)
    out = jnp.einsum('bhgs,bshd->bhgd', p.astype(BF), v[rows, safe],
                     preferred_element_type=F32)
    return out.reshape(q.shape).astype(BF)


def _head_pair(buf, pair, valid_rows):
    # Like the strided loads in JAX TPU ragged paged attention, load packed
    # bf16 pairs as words. The stride between tokens is four words per lane.
    if jax.default_backend() == 'tpu':
        packed = buf.reshape(TILE * 8, 128).bitcast(jnp.uint32)
    else:
        # TPU interpret mode can't apply a reshape/bitcast to a Ref.
        packed = pltpu.bitcast(buf[...].reshape(TILE * 8, 128), jnp.uint32)
    words = packed[pair::4, :]
    words = jnp.where(valid_rows, words, jnp.uint32(0))
    lo = pltpu.bitcast(words << 16, F32)
    hi = pltpu.bitcast(words & jnp.uint32(0xffff0000), F32)
    return jnp.concatenate((lo, hi), axis=1).astype(BF)


def _decode(lengths, q_ref, k_ref, v_ref, out_ref, buffers, sems, scores):
    b = pl.program_id(0)
    n = lengths[b]
    tiles = pl.cdiv(n, TILE)

    def copy(src, t):
        # Limit the DMA itself to the prefix, even on the last partial tile.
        start = t * TILE
        size = jnp.minimum(n - start, TILE)
        slot = t & 1
        return pltpu.make_async_copy(
            src.at[b, pl.ds(start, size), :, :],
            buffers.at[slot, pl.ds(0, size), :, :],
            sems.at[slot])

    def get_tile(src, t):
        @pl.when(t + 1 < tiles)
        def prefetch():
            copy(src, t + 1).start()

        copy(src, t).wait()
        return buffers.at[t & 1]

    copy(k_ref, 0).start()
    # Each 8x256 query block has two 4x128 diagonal blocks. This gives
    # the MXU one matrix product per pair and a full 8 rows of scores.
    q = q_ref[...].astype(F32)
    first = (lax.broadcasted_iota(jnp.int32, (32, 128), 0) & 4) == 0
    qp = jnp.concatenate((jnp.where(first, q, 0.), jnp.where(first, 0., q)),
                         axis=1)
    token = lax.broadcasted_iota(jnp.int32, (TILE, 128), 0)
    column = lax.broadcasted_iota(jnp.int32, (32, TILE), 1)

    def qk_step(t, maxima):
        buf = get_tile(k_ref, t)
        remaining = n - t * TILE
        valid = token < remaining
        products = []
        for i in range(4):
            key = _head_pair(buf, i, valid)
            query = qp[8 * i:8 * i + 8, :].astype(BF)
            products.append(lax.dot_general(
                query, key, (((1,), (1,)), ((), ())), preferred_element_type=F32))
        logits = jnp.concatenate(products, axis=0).astype(BF).astype(F32)
        scaled = (logits * SCALE).astype(BF).astype(F32)
        masked = jnp.where(column < remaining, scaled, -jnp.inf)
        scores[t, :, :] = masked
        return jnp.maximum(maxima, masked)

    # Keep the scores on chip so that p is rounded only after normalization.
    # Reduce along the tile index first, then horizontally once per request.
    maxima = lax.fori_loop(0, tiles, qk_step, jnp.full((32, TILE), -jnp.inf))
    copy(v_ref, 0).start()
    peak = jnp.max(maxima, axis=1, keepdims=True)

    def exp_step(t, totals):
        weight = jnp.exp(scores[t, :, :] - peak)
        scores[t, :, :] = weight
        return totals + weight

    totals = lax.fori_loop(0, tiles, exp_step, jnp.zeros((32, TILE), F32))
    inv = 1.0 / jnp.sum(totals, axis=1, keepdims=True)

    def pv_step(t, acc):
        buf = get_tile(v_ref, t)
        p = scores[t, :, :] * inv
        valid = token < n - t * TILE
        partials = []
        for i in range(4):
            val = _head_pair(buf, i, valid)
            prob = p[8 * i:8 * i + 8, :].astype(BF)
            partials.append(jnp.dot(prob, val, preferred_element_type=F32))
        return acc + jnp.concatenate(partials, axis=0)

    out = lax.fori_loop(0, tiles, pv_step, jnp.zeros((32, 256), F32))
    # Retain each group's product with its own half of the value matrix.
    out_ref[...] = jnp.where(first, out[:, :128], out[:, 128:]).astype(BF)


def run(q, k_cache, v_cache, seq_lens):
    batch, capacity, heads, dim = k_cache.shape
    if (heads, q.shape[1], dim) != (8, 32, 128) or capacity % TILE:
        return _small(q, k_cache, v_cache, seq_lens)

    request = pl.BlockSpec((None, 32, 128), lambda b, lengths: (b, 0, 0))
    cache = pl.BlockSpec(memory_space=pltpu.HBM)
    spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1,
        grid=(batch,),
        in_specs=(request, cache, cache),
        out_specs=request,
        scratch_shapes=(
            pltpu.VMEM((2, TILE, 8, 128), BF),
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.VMEM((capacity // TILE, 32, TILE), F32),
        ),
    )
    kwargs = {} if jax.default_backend() == 'tpu' else dict(
        interpret=pltpu.InterpretParams())
    return pl.pallas_call(
        _decode, grid_spec=spec, out_shape=jax.ShapeDtypeStruct(q.shape, q.dtype),
        **kwargs)(seq_lens, q, k_cache, v_cache)

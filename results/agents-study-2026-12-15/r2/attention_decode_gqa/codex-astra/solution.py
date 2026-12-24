"""Decode attention for a contiguous, token-major GQA cache."""
import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _scale(scores):
    # Round the inner product and the scaled score separately.
    rounded = scores.astype(jnp.bfloat16).astype(jnp.float32)
    return (rounded * (128 ** -0.5)).astype(jnp.bfloat16).astype(jnp.float32)


def _small(q, k, v, lengths):
    batch, capacity, heads, dim = k.shape
    queries = q.reshape(batch, heads, -1, dim)
    positions = jnp.arange(capacity)[None, :]
    indices = jnp.minimum(positions, lengths[:, None] - 1)
    rows = jnp.arange(batch)[:, None]
    scores = jnp.einsum("bhgd,bthd->bhgt", queries, k[rows, indices],
                        preferred_element_type=jnp.float32)
    valid = positions < lengths[:, None]
    logits = jnp.where(valid[:, None, None, :], _scale(scores), -jnp.inf)
    p = jax.nn.softmax(logits, axis=-1).astype(jnp.bfloat16)
    out = jnp.einsum("bhgt,bthd->bhgd", p, v[rows, indices],
                     preferred_element_type=jnp.float32)
    return out.reshape(q.shape).astype(q.dtype)


def _decode(lengths, q, k, v, out, buffers, sems, scores):
    b = pl.program_id(0)
    length = lengths[b]
    _, block, heads, dim = buffers.shape
    width = block * heads
    nblocks = lax.div(length + block - 1, block)
    shape = (q.shape[0], width)

    # Stream all KV heads of a token together. Each DMA copies whole
    # [heads, dim] planes, including for a partial final block.
    def transfer(cache, i):
        start = i * block
        count = jnp.minimum(block, length - start)
        slot = i & 1
        return pltpu.make_async_copy(
            cache.at[b].at[pl.ds(start, count), :, :],
            buffers.at[slot].at[pl.ds(0, count), :, :],
            sems.at[slot],
        )

    def start_copy(cache, i):
        # Clear only a short tile. In particular, there must be no NaNs
        # in the unused rows when multiplying V by zero probabilities.
        @pl.when((i + 1) * block > length)
        def pad():
            buffers[i & 1, :, :, :] = jnp.zeros((block, heads, dim), buffers.dtype)

        transfer(cache, i).start()

    def read_block(cache, i):
        @pl.when(i + 1 < nblocks)
        def prefetch():
            start_copy(cache, i + 1)

        transfer(cache, i).wait()
        # Each [8, 128] plane is one complete float32 vector tile.
        data = buffers[i & 1, :, :, :].astype(jnp.float32)
        return data.reshape(width, dim).astype(buffers.dtype)

    # Column t*8+h of QK belongs only to query rows 4*h through 4*h+3.
    # Flattening makes both products dense and avoids a cache transpose.
    query = q[...]
    col = lax.broadcasted_iota(jnp.int32, shape, 1)
    row = lax.broadcasted_iota(jnp.int32, shape, 0)
    same_head = (col & 7) == (row >> 2)

    def compute_scores(i, maximum):
        keys = read_block(k, i)
        raw = lax.dot_general(query, keys, (((1,), (1,)), ((), ())),
                              preferred_element_type=jnp.float32)
        keep = same_head & (col < (length - i * block) * heads)
        logits = jnp.where(keep, _scale(raw), -jnp.inf)
        scores[i, :, :] = logits
        return jnp.maximum(maximum, logits)

    start_copy(k, jnp.int32(0))
    maxima = lax.fori_loop(0, nblocks, compute_scores, jnp.full(shape, -jnp.inf))
    maximum = jnp.max(maxima, axis=1, keepdims=True)

    # Reuse the score buffer for unnormalized float32 weights. Accumulate
    # vertically across tiles before doing a single horizontal reduction.
    def exponentiate(i, total):
        weights = jnp.exp(scores[i, :, :] - maximum)
        scores[i, :, :] = weights
        return total + weights

    start_copy(v, jnp.int32(0))
    sums = lax.fori_loop(0, nblocks, exponentiate, jnp.zeros(shape, jnp.float32))
    inv_sum = lax.reciprocal(jnp.sum(sums, axis=1, keepdims=True))

    def weighted_sum(i, acc):
        values = read_block(v, i)
        p = (scores[i, :, :] * inv_sum).astype(jnp.bfloat16)
        return acc + jnp.dot(p, values, preferred_element_type=jnp.float32)

    result = lax.fori_loop(0, nblocks, weighted_sum, jnp.zeros(q.shape, jnp.float32))
    out[...] = result.astype(out.dtype)


def run(q, k_cache, v_cache, seq_lens):
    batch, capacity, heads, dim = k_cache.shape
    if (q.shape[1], heads, dim) != (32, 8, 128):
        return _small(q, k_cache, v_cache, seq_lens)

    block = 128
    tiles = (capacity + block - 1) // block
    q_spec = pl.BlockSpec((None, q.shape[1], dim), lambda b, _: (b, 0, 0))
    cache_spec = pl.BlockSpec(memory_space=pl.ANY)
    grid = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1,
        grid=(batch,),
        in_specs=[q_spec, cache_spec, cache_spec],
        out_specs=q_spec,
        scratch_shapes=(
            pltpu.VMEM((2, block, heads, dim), k_cache.dtype),
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.VMEM((tiles, q.shape[1], block * heads), jnp.float32),
        ),
    )
    options = {} if jax.default_backend() == "tpu" else dict(interpret=pltpu.InterpretParams())
    return pl.pallas_call(
        _decode, grid_spec=grid, out_shape=jax.ShapeDtypeStruct(q.shape, q.dtype),
        **options,
    )(seq_lens, q, k_cache, v_cache)

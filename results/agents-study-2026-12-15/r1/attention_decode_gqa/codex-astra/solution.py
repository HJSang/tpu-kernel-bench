"""Single-token grouped-query attention over a contiguous BF16 cache."""

import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp


_SCALE = 128.0 ** -0.5
_BLOCK = 256


def _scale(scores):
    # Both the dot result and the scaled logits have BF16 rounding points.
    rounded = scores.astype(jnp.bfloat16).astype(jnp.float32)
    return (rounded * _SCALE).astype(jnp.bfloat16).astype(jnp.float32)


def _small(q, k, v, lengths):
    batch, capacity, heads, dim = k.shape
    q = q.reshape(batch, heads, -1, dim)
    t = jnp.arange(capacity)[None, :]
    pos = jnp.minimum(t, lengths[:, None] - 1)
    rows = jnp.arange(batch)[:, None]
    keys = k[rows, pos]
    values = v[rows, pos]
    dots = jnp.einsum('bhgd,bthd->bhgt', q, keys, preferred_element_type=jnp.float32)
    scores = jnp.where((t < lengths[:, None])[:, None, None, :], _scale(dots), -jnp.inf)
    p = jax.nn.softmax(scores).astype(jnp.bfloat16)
    out = jnp.einsum('bhgt,bthd->bhgd', p, values, preferred_element_type=jnp.float32)
    return out.reshape(batch, -1, dim).astype(jnp.bfloat16)


def _head_pairs(tile):
    # Two consecutive BF16 heads occupy the low/high halves of one word.
    # Stride over words in VMEM so each MXU operand is [time, head_dim].
    n, heads, dim = tile.shape
    if jax.default_backend() == "tpu":
        words = tile.reshape(n * heads, dim).bitcast(jnp.uint32)
    else:
        # The TPU interpreter cannot reshape a Ref. Do the same bitcast
        # on the loaded tile instead.
        words = pltpu.bitcast(tile[...].reshape(n * heads, dim), jnp.uint32)
    for pair in range(heads // 2):
        w = words[pair::heads // 2, :]
        lo = pltpu.bitcast(w << 16, jnp.float32)
        hi = pltpu.bitcast(w & jnp.uint32(0xffff0000), jnp.float32)
        yield 2 * pair, lo.astype(jnp.bfloat16)
        yield 2 * pair + 1, hi.astype(jnp.bfloat16)


def _decode(lengths, q, k, v, out, buffers, sems, scores):
    b = pl.program_id(0)
    length = lengths[b]
    count = pl.cdiv(length, _BLOCK)
    heads, group, dim = q.shape
    capacity = scores.shape[-1]

    def transfer(cache, i):
        start = i * _BLOCK
        size = jnp.minimum(length - start, _BLOCK)
        slot = i % 2
        return pltpu.make_async_copy(
            cache.at[b, pl.ds(start, size), :, :],
            buffers.at[slot, pl.ds(0, size), :, :],
            sems.at[slot],
        )

    def prefetch(cache, i):
        # Zero only a partial tile. The transfer never touches the cache tail.
        @pl.when((i + 1) * _BLOCK > length)
        def clear():
            buffers[i % 2, ...] = jnp.zeros(buffers.shape[1:], buffers.dtype)

        transfer(cache, i).start()

    def get_tile(cache, i):
        @pl.when(i + 1 < count)
        def next_tile():
            prefetch(cache, i + 1)

        transfer(cache, i).wait()
        return buffers.at[i % 2]

    def qk(i, _):
        keys = get_tile(k, i)
        for h, key in _head_pairs(keys):
            dot = lax.dot_general(
                q[h, :, :], key, (((1,), (1,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
            scores[h, :, pl.ds(i * _BLOCK, _BLOCK)] = _scale(dot)

    prefetch(k, 0)
    lax.fori_loop(0, count, qk, None)
    prefetch(v, 0)

    def normalize(h, _):
        cols = lax.broadcasted_iota(jnp.int32, (group, capacity), 1)
        logits = jnp.where(cols < length, scores[h, :, :], -jnp.inf)
        weights = jnp.exp(logits - jnp.max(logits, axis=1, keepdims=True))
        scores[h, :, :] = weights / jnp.sum(weights, axis=1, keepdims=True)

    lax.fori_loop(0, heads, normalize, None)

    def pv(i, sums):
        values = get_tile(v, i)
        result = []
        for h, value in _head_pairs(values):
            p = scores[h, :, pl.ds(i * _BLOCK, _BLOCK)].astype(jnp.bfloat16)
            result.append(sums[h] + jnp.dot(p, value, preferred_element_type=jnp.float32))
        return tuple(result)

    acc = (jnp.zeros((group, dim), jnp.float32),) * heads
    acc = lax.fori_loop(0, count, pv, acc)
    for h in range(heads):
        out[h, :, :] = acc[h].astype(jnp.bfloat16)


def run(q, k_cache, v_cache, seq_lens):
    batch, capacity, heads, dim = k_cache.shape
    if capacity % _BLOCK or heads % 2:
        return _small(q, k_cache, v_cache, seq_lens)

    group = q.shape[1] // heads
    grouped = q.reshape(batch, heads, group, dim)
    request = pl.BlockSpec((None, heads, group, dim), lambda b, *_: (b, 0, 0, 0))
    cache = pl.BlockSpec(memory_space=pl.ANY)
    grid = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1,
        grid=(batch,),
        in_specs=[request, cache, cache],
        out_specs=request,
        scratch_shapes=[
            pltpu.VMEM((2, _BLOCK, heads, dim), q.dtype),
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.VMEM((heads, group, capacity), jnp.float32),
        ],
    )
    kernel = pl.pallas_call(
        _decode,
        out_shape=jax.ShapeDtypeStruct(grouped.shape, grouped.dtype),
        grid_spec=grid,
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else False,
    )
    return kernel(seq_lens, grouped, k_cache, v_cache).reshape(q.shape)

"""Lightning indexer for 128-key pages with 128-dimensional E4M3 keys."""

import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _page(cache, p):
    # Each word contains the same feature of four successive keys. Even
    # 128-word rows hold features and odd rows start with the scale word.
    keys = pltpu.bitcast(cache[p, pl.ds(0, 32, stride=2), :], jnp.float8_e4m3fn)
    exponents = pltpu.bitcast(cache[p, pl.ds(1, 32, stride=2), :], jnp.uint8)
    scales = pltpu.bitcast(exponents[:, :1].T, jnp.float8_e8m0fnu)
    return keys, scales.astype(jnp.float32)


def _select(scores):
    # Keep all rows in the loop together to overlap cross-lane reductions.
    lanes = lax.broadcasted_iota(jnp.int32, (scores.shape[0], 128), 1)
    positions = lax.broadcasted_iota(jnp.int32, scores.shape, 1)

    def take_one(i, carry):
        remaining, winners = carry
        best = jnp.max(remaining, axis=1, keepdims=True)
        # Break ties by the smallest logical index. The FP32 min reduction
        # needs one lane reduction and represents every index exactly.
        candidates = jnp.where(remaining == best, positions, scores.shape[1])
        idx = jnp.min(candidates.astype(jnp.float32), axis=1, keepdims=True)
        idx = idx.astype(jnp.int32)
        remaining = jnp.where(positions == idx, -jnp.inf, remaining)
        winner = jnp.where(best > -jnp.inf, idx, -1)
        return remaining, jnp.where(lanes == i, winner, winners)

    _, winners = lax.fori_loop(0, 16, take_one, (scores, jnp.zeros_like(lanes)))
    return winners[:, :16]


def _kernel(lens, pages, cu, q, weights, cache, out, scratch):
    nt = q.shape[0]
    nseq = lens.shape[0]
    npage = pages.shape[0] // nseq
    # Use a uniform dot shape even when the table has an odd page count.
    pages_per_dot = 2 if npage % 2 == 0 else 1

    if cache.dtype == jnp.uint8:
        cache = cache.bitcast(jnp.uint32).reshape(cache.shape[0], 64, 128)
    if nt % 8:
        scratch[nt // 8 * 8:, :] = jnp.full((8, npage * 128), -jnp.inf, jnp.float32)

    @pl.loop(0, nt)
    def score_token(t):
        # All metadata is in SMEM. Query t is offset end - 1 - t from
        # the final key in its sequence.
        seq = sum((t >= cu[i]).astype(jnp.int32) for i in range(1, nseq))
        end = cu[seq + 1]
        visible = jnp.where((t >= cu[0]) & (t < end), lens[seq] - end + t + 1, 0)
        query = q[t]
        w = weights[pl.ds(t, 1)].T
        blocks = []
        for j in range(0, npage, pages_per_dot):
            keys, scales = zip(*(
                _page(cache, pages[seq * npage + k])
                for k in range(j, j + pages_per_dot)
            ))
            # FP8 values widen exactly. Apply the shared positive scale
            # once, after the weighted FP32 sum across heads.
            products = lax.dot_general(
                query, jnp.concatenate(keys, axis=0).astype(jnp.bfloat16),
                (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32,
            )
            row = jnp.sum(jnp.maximum(products, 0.0) * w, axis=0, keepdims=True)
            blocks.append(row * jnp.concatenate(scales, axis=1))
        scores = jnp.concatenate(blocks, axis=1)
        pos = lax.broadcasted_iota(jnp.int32, scores.shape, 1)
        scratch[pl.ds(t, 1), :] = jnp.where(pos < visible, scores, -jnp.inf)

    out[...] = _select(scratch[...])


def run(q, indexer_weights, cache_kv, seq_lens, page_indices, cu_q_lens,
        distribution):
    del distribution
    nt, heads, _ = q.shape
    npage = page_indices.shape[0] // seq_lens.shape[0]
    padded = pl.cdiv(nt, 8) * 8
    if heads < 64:
        q = jnp.pad(q, ((0, 0), (0, 64 - heads), (0, 0)))
        indexer_weights = jnp.pad(indexer_weights, ((0, 0), (0, 64 - heads)))

    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
        # The interpreter lacks ref bitcasts. Build the same packed word
        # view before entering the kernel so the strided reads are tested.
        words = lax.bitcast_convert_type(cache_kv.swapaxes(-1, -2), jnp.uint32)
        cache_kv = words.reshape(cache_kv.shape[0], 64, 128)

    # One VMEM window for the entire batch, including the 12 MiB cache.
    kernel = pl.pallas_call(
        _kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3, grid=(1,),
            in_specs=[pl.BlockSpec()] * 3, out_specs=pl.BlockSpec(),
            scratch_shapes=[pltpu.VMEM((padded, npage * 128), jnp.float32)],
        ),
        out_shape=jax.ShapeDtypeStruct((padded, 16), jnp.int32),
        **kwargs,
    )
    indices = kernel(seq_lens, page_indices, cu_q_lens, q, indexer_weights, cache_kv)
    return jnp.sort(indices[:nt], axis=-1, stable=False)

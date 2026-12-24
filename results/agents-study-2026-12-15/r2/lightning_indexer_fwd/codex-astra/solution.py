"""Lightning indexer for 128-position pages with 128-dimensional keys.

Keep the cache and scores in VMEM. Score in token order, then read the
scores in groups of eight tokens so each lane reduction serves eight queries.
"""

import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _tree(op, xs):
    while len(xs) > 1:
        xs = [op(a, b) for a, b in zip(xs[::2], xs[1::2])]
    return xs[0]


def _sort_indices(x, lane):
    # Ten stages, all partners in the same vector. Only lanes 0:16 are used.
    for size in (2, 4, 8, 16):
        d = size // 2
        while d:
            other = jnp.take_along_axis(
                x, lane ^ d, axis=1, mode="promise_in_bounds",
                wrap_negative_indices=False)
            lo = ((lane & d) == 0) == ((lane & size) == 0)
            x = jnp.where(lo, jnp.minimum(x, other), jnp.maximum(x, other))
            d //= 2
    return x


def _winners(tiles):
    """One 8x128 vreg per logical page. Each sublane is a query."""
    lane = lax.broadcasted_iota(jnp.int32, (8, 128), 1)
    positions = tuple(lane + 128 * i for i in range(len(tiles)))
    end = len(tiles) * 128

    def extract(k, state):
        xs, result = state
        # Reduce across pages first so only one cross-lane max is needed.
        peak = jnp.max(_tree(jnp.maximum, xs), axis=1, keepdims=True)
        # Resolve cutoff ties exactly, including ties across pages.
        matches = [jnp.where(x == peak, p, end) for x, p in zip(xs, positions)]
        idx = jnp.min(_tree(jnp.minimum, matches), axis=1, keepdims=True)
        xs = tuple(jnp.where(p == idx, -jnp.inf, x)
                   for p, x in zip(positions, xs))
        winner = jnp.where(peak == -jnp.inf, -1, idx)
        return xs, jnp.where(lane == k, winner, result)

    _, result = lax.fori_loop(0, 16, extract, (tiles, jnp.full_like(lane, -1)))
    return _sort_indices(result, lane)


def _kernel(lens, pages, cu, q, w, cache, out, scores):
    nseq = lens.shape[0]
    nt, heads, dim = q.shape
    npage = pages.shape[0] // nseq
    # Four consecutive positions occupy the four bytes of a TPU word.
    # Each group of four has one row of 128 key words and one scale row.
    if cache.dtype == jnp.uint8:
        cache = cache.bitcast(jnp.uint32).reshape(cache.shape[0] * 64, 128)
    padded = out.shape[0]
    pitch = scores.shape[0] // padded
    width = pitch - 8
    empty = jnp.full((width, 128), -jnp.inf, jnp.float32)

    def clear(t, _):
        scores[pl.ds(t * pitch, width), :] = empty

    lax.fori_loop(0, padded, clear, None)
    pos = (lax.broadcasted_iota(jnp.int32, (8, 128), 0) * 128 +
           lax.broadcasted_iota(jnp.int32, (8, 128), 1))

    def sequence(s, _):
        start, stop = cu[s], cu[s + 1]
        length = lens[s]
        blocks = (length + 1023) // 1024

        def score(t, nq):
            rows = q[pl.ds(t, nq)].reshape(nq * heads, dim)
            weight = jnp.concatenate([w[t + i].T for i in range(nq)], axis=0)
            # The last token of this sequence sees exactly 'length' keys.
            limit = length - stop + t + 1

            def tile(j, _):
                # Eight pages give one full score vector per query. Split
                # the dot products to keep the live logits small.
                parts = []
                chunk = 4 if nq == 1 else 2
                for u in range(0, 8, chunk):
                    key_words, scale_words = [], []
                    for p in range(u, u + chunk):
                        offset = j * 8 + p
                        if npage % 8:
                            offset = jnp.minimum(offset, npage - 1)
                        page = pages[s * npage + offset]
                        row = page * 64
                        key_words.append(cache[pl.ds(row, 32, stride=2), :])
                        scale_words.append(cache[pl.ds(row + 1, 32, stride=2), :])
                    keys = pltpu.bitcast(jnp.concatenate(key_words, axis=0),
                                         jnp.float8_e4m3fn)
                    scale_bytes = pltpu.bitcast(jnp.concatenate(scale_words, axis=0),
                                                jnp.uint8)
                    scale = pltpu.bitcast(scale_bytes[:, :1].T, jnp.float8_e8m0fnu)
                    dots = jnp.einsum("hd,kd->hk", rows, keys.astype(jnp.bfloat16),
                                      preferred_element_type=jnp.float32)
                    weighted = jnp.maximum(dots, 0.) * weight
                    total = weighted.reshape(nq, heads, chunk * 128).sum(axis=1)
                    parts.append(total * scale.astype(jnp.bfloat16).astype(jnp.float32))
                values = jnp.concatenate(parts, axis=1).reshape(nq, 8, 128)
                for i in range(nq):
                    valid = pos < (limit + i - j * 1024)
                    scores[pl.ds((t + i) * pitch + j * 8, 8), :] = jnp.where(
                        valid, values[i], -jnp.inf)

            lax.fori_loop(0, blocks, tile, None)

        first_single = start
        if nt > nseq:
            # A four-query block fills 256 MXU rows at 64 heads. Never
            # pad a short sequence to the block size or cross its boundary.
            groups = (stop - start) // 4
            lax.fori_loop(0, groups, lambda g, _: score(start + g * 4, 4), None)
            first_single = start + groups * 4
        lax.fori_loop(first_single, stop, lambda t, _: score(t, 1), None)

    lax.fori_loop(0, nseq, sequence, None)

    def select(g, _):
        # Extra 8 rows in the pitch reduce bank conflicts on strided reads.
        tiles = tuple(scores[pl.ds(g * 8 * pitch + p, 8, stride=pitch), :]
                      for p in range(width))
        out[pl.ds(g * 8, 8), :] = _winners(tiles)

    lax.fori_loop(0, padded // 8, select, None)


def run(q, indexer_weights, cache_kv, seq_lens, page_indices, cu_q_lens,
        distribution):
    del distribution
    nt, heads, _ = q.shape
    padded = (nt + 7) // 8 * 8
    # A whole number of 8-page tiles and a power of two for the reduction.
    pages_per_seq = page_indices.shape[0] // seq_lens.shape[0]
    width = 1 << max(3, (pages_per_seq - 1).bit_length())
    if heads < 16:
        q = jnp.pad(q, ((0, 0), (0, 16 - heads), (0, 0)))
        indexer_weights = jnp.pad(indexer_weights, ((0, 0), (0, 16 - heads)))
    interpret = False if jax.default_backend() == "tpu" else pltpu.InterpretParams()
    if interpret:
        # The interpreter lacks bitcast/reshape transforms on refs. Supply
        # the same word view explicitly to the interpreted kernel.
        cache_kv = lax.bitcast_convert_type(
            cache_kv.swapaxes(2, 3), jnp.uint32).reshape(-1, 128)
    indices = pl.pallas_call(
        _kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3, grid=(1,),
            scratch_shapes=[pltpu.VMEM((padded * (width + 8), 128), jnp.float32)]),
        out_shape=jax.ShapeDtypeStruct((padded, 128), jnp.int32),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",), disable_bounds_checks=True,
            vmem_limit_bytes=48 * 1024**2),
        interpret=interpret,
    )(seq_lens, page_indices, cu_q_lens, q, indexer_weights[:, None, :], cache_kv)
    return indices[:nt, :16]

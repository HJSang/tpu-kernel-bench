"""Paged lightning indexer for 128-wide keys and a short, ragged batch."""
import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _select(scores):
    """Take sixteen stable maxima in parallel for eight rows."""
    pos = lax.broadcasted_iota(jnp.int32, scores.shape, 1)
    lanes = lax.broadcasted_iota(jnp.int32, (8, 128), 1)

    def pop(i, state):
        values, winners = state
        best = jnp.max(values, axis=1, keepdims=True)
        first = jnp.min(jnp.where(values == best, pos, scores.shape[1]),
                        axis=1, keepdims=True)
        values = jnp.where(pos == first, -jnp.inf, values)
        winner = jnp.where(best > -jnp.inf, first, -1)
        winners = jnp.where(lanes == i, winner, winners)
        return values, winners

    _, winners = lax.fori_loop(0, 16, pop, (scores, jnp.zeros_like(lanes)))
    # Sort independent runs of 16 lanes within one vector register.
    for size in (2, 4, 8, 16):
        step = size // 2
        while step:
            partner = jnp.take_along_axis(
                winners, lanes ^ step, axis=1, mode="promise_in_bounds",
                wrap_negative_indices=False)
            low = ((lanes & step) == 0) == ((lanes & size) == 0)
            winners = jnp.where(low, jnp.minimum(winners, partner),
                                jnp.maximum(winners, partner))
            step //= 2
    return winners[:, :16]


def _pitch(npage):
    # The selection loop loads eight queries at this row stride. Keeping
    # the stride at 8 mod 16 spreads each load over four VMEM banks.
    return npage if npage % 16 else npage + 8


def _kernel(lens, pages, cu, q, weights, cache, out, scratch):
    nseq = lens.shape[0]
    tokens, heads, dim = q.shape
    npage = pages.shape[0] // nseq
    pitch = _pitch(npage)

    def sequence(s, _):
        start, end = cu[s], cu[s + 1]
        length = lens[s]

        chunks = (length + 1023) // 1024

        def query(t, count):
            rows = q[pl.ds(t, count)].reshape(count * heads, dim)
            w = weights[pl.ds(t, count)].reshape(count * heads, 128)
            limit = length - end + t + 1

            def chunk(c, _):
                # Gather eight pages locally, giving four 256-column MXU
                # tiles. All queries in the group share the same keys.
                base = s * npage + c * 8
                records = jnp.concatenate(
                    [cache[pages[base + p]] for p in range(8)], axis=0)
                keys = pltpu.bitcast(records[:, :128], jnp.float8_e4m3fn)
                scales = pltpu.bitcast(records[:, 128:129].T,
                                       jnp.float8_e8m0fnu)
                dots = lax.dot_general(
                    rows, keys.astype(jnp.bfloat16),
                    (((1,), (1,)), ((), ())),
                    preferred_element_type=jnp.float32)
                weighted = jnp.maximum(dots, 0.) * jnp.tile(w, (1, 8))

                # Pack each head reduction into one register before applying
                # the common per-key scales and query-specific causal mask.
                scale = scales.astype(jnp.bfloat16).astype(jnp.float32)
                scale = scale.reshape(8, 128)
                pos = (128 * lax.broadcasted_iota(jnp.int32, (8, 128), 0)
                       + lax.broadcasted_iota(jnp.int32, (8, 128), 1))
                cutoff = limit - c * 1024
                for i in range(count):
                    block = weighted[i * heads:(i + 1) * heads]
                    reduced = block.sum(axis=0, keepdims=True).reshape(8, 128)
                    scores = jnp.where(pos < cutoff + i, reduced * scale, -jnp.inf)
                    r = (t + i) * pitch + c * 8
                    scratch[pl.ds(r, 8), :] = scores

            def fill(c, _):
                for i in range(count):
                    r = (t + i) * pitch + c * 8
                    scratch[pl.ds(r, 8), :] = jnp.full((8, 128), -jnp.inf)

            lax.fori_loop(0, chunks, chunk, None)
            lax.fori_loop(chunks, npage // 8, fill, None)

        # Group four adjacent queries only within the same sequence.
        # Decode and any residual tokens use a single-query dot.
        if tokens > nseq:
            groups = (end - start) // 4
            lax.fori_loop(0, groups, lambda i, _: query(start + 4 * i, 4), None)
            start += groups * 4
        lax.fori_loop(start, end, lambda t, _: query(t, 1), None)

    lax.fori_loop(0, nseq, sequence, None)

    def pad_row(t, _):
        scratch[pl.ds(t * pitch, pitch), :] = jnp.full((pitch, 128), -jnp.inf)

    lax.fori_loop(cu[nseq], out.shape[0], pad_row, None)

    def select_group(g, _):
        tiles = [scratch[pl.ds(g * 8 * pitch + p, 8, stride=pitch), :]
                 for p in range(npage)]
        out[pl.ds(g * 8, 8), :] = _select(jnp.concatenate(tiles, axis=1))

    lax.fori_loop(0, out.shape[0] // 8, select_group, None)


def run(q, indexer_weights, cache_kv, seq_lens, page_indices, cu_q_lens,
        distribution):
    del distribution
    tokens, heads, _ = q.shape
    nseq = seq_lens.size
    npage = page_indices.size // nseq
    if npage % 8:
        page_indices = jnp.pad(page_indices.reshape(nseq, npage),
                               ((0, 0), (0, -npage % 8))).reshape(-1)
        npage = page_indices.size // nseq
    if heads % 16:
        q = jnp.pad(q, ((0, 0), (0, -heads % 16), (0, 0)))
        indexer_weights = jnp.pad(indexer_weights, ((0, 0), (0, -heads % 16)))

    cache = cache_kv.reshape(cache_kv.shape[0], 128, 256)
    # Expand once per call, so that every chunk has lane-aligned weights.
    weights = jnp.broadcast_to(indexer_weights[:, :, None], q.shape)
    padded = pl.cdiv(tokens, 8) * 8
    pitch = _pitch(npage)
    kernel = pl.pallas_call(
        _kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3, grid=(1,),
            scratch_shapes=[pltpu.VMEM((padded * pitch, 128), jnp.float32)]),
        out_shape=jax.ShapeDtypeStruct((padded, 16), jnp.int32),
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=48 * 1024 * 1024),
        interpret=(pltpu.InterpretParams()
                   if jax.default_backend() != "tpu" else False),
        name="paged_indexer")
    result = kernel(seq_lens, page_indices, cu_q_lens, q, weights, cache)
    return result[:tokens]

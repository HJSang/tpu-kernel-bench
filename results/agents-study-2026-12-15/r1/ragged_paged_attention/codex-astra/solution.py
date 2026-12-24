"""Single-core paged grouped-query attention, specialized for decode batches."""

import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


_MASK = -0.7 * float(jnp.finfo(jnp.float32).max)


def _attention(q, k, v, valid):
    logits = lax.dot_general(
        q, k, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
    )
    logits = jnp.where(valid, logits * (q.shape[-1] ** -0.5), _MASK)
    p = jnp.exp(logits - jnp.max(logits, axis=1, keepdims=True))
    total = jnp.sum(p, axis=1, keepdims=True)
    weighted = jnp.dot(p.astype(v.dtype), v, preferred_element_type=jnp.float32)
    denom = jnp.broadcast_to(total, weighted.shape)
    return (weighted * pltpu.reciprocal(denom, full_range=False)).astype(q.dtype)


def _unpack(pairs):
    # K and V are the low and high halfwords of one TPU sublane.
    k = pltpu.bitcast(pairs << 16, jnp.float32)
    v = pltpu.bitcast(pairs & jnp.uint32(0xffff0000), jnp.float32)
    return k.astype(jnp.bfloat16), v.astype(jnp.bfloat16)


def _paged_attention(q, kv_pages, kv_lens, page_indices, cu_q_lens):
    tokens, heads, dim = q.shape
    seqs, max_pages = page_indices.shape
    _, page_size, combined, _ = kv_pages.shape
    kv_heads = combined // 2
    group = heads // kv_heads
    # Both the GQA ratio and the number of KV heads are powers of two.
    group_shift = group.bit_length() - 1
    mixed = tokens != seqs
    n_decode = seqs - int(mixed)
    q_block = min(tokens, 32)
    pages_per_tile = max(1, max_pages // 4)
    tile = pages_per_tile * page_size
    capacity = max_pages * page_size
    interpret = jax.default_backend() != "tpu"
    q_shape = (tokens, kv_heads, group, dim) if mixed else q.shape

    def kernel(lens, table, starts, queries, cache, output, buffers, sems):
        def prefetch(seq, slot, count):
            # Each DMA is a whole, contiguous page. Issue several at a time
            # to keep the scalar loop short even on the 32-page workload.
            @pl.loop(0, count)
            def issue(i):
                for p in range(pages_per_tile):
                    page = i * pages_per_tile + p
                    pltpu.async_copy(
                        cache.at[table[seq, page]],
                        buffers.at[slot, page],
                        sems.at[slot],
                    )

        def receive(slot, width):
            # All page DMAs for this slot add to the same semaphore.
            region = buffers.at[slot, pl.ds(0, width // page_size)]
            pltpu.make_async_copy(region, region, sems.at[slot]).wait()
            if interpret:
                # The CPU interpreter supports vector but not ref bitcasts.
                block = region[...].reshape(width * combined, dim)
                return pltpu.bitcast(block, jnp.uint32)
            return buffers.at[slot].reshape(capacity * combined, dim).bitcast(
                jnp.uint32
            )

        def sequence(i):
            # The sole prefill sequence is handled separately.
            return jnp.where(i == 0, 0, i + 1) if mixed else i

        def prefetch_decode(i):
            s = sequence(i)
            prefetch(s, i & 3, pl.cdiv(lens[s], tile))

        def decode(i, length, width):
            words = receive(i & 3, width)
            # Only the last tile can be partial. Clear both halves of
            # unused pairs so even non-finite padding is harmless.
            split = (width - tile) * kv_heads
            tail = words[split:width * kv_heads, :]
            pos = lax.broadcasted_iota(jnp.int32, tail.shape, 0)
            pairs = jnp.where(pos < length * kv_heads - split, tail, jnp.uint32(0))
            if split:
                pairs = jnp.concatenate((words[:split, :], pairs), axis=0)
            k, v = _unpack(pairs)

            token = starts[sequence(i)] if mixed else i
            query = queries[token].reshape(heads, dim)
            shape = (heads, width * kv_heads)
            col = lax.broadcasted_iota(jnp.int32, shape, 1)
            row = lax.broadcasted_iota(jnp.int32, shape, 0)
            # The two KV heads alternate across columns. Fold both groups
            # into one 8-row MXU operation and one pair of row reductions.
            same_head = (col & (kv_heads - 1)) == (row >> group_shift)
            valid = (col < length * kv_heads) & same_head
            result = _attention(query, k, v, valid)
            output[token] = result.reshape(q_shape[1:])

        def prefill(length, width):
            words = receive(3, width)
            # Packed row r corresponds to absolute KV position length - end + r.
            base = length - starts[2]
            keys, values = [], []
            for h in range(kv_heads):
                pairs = words[h:width * kv_heads:kv_heads, :]
                live = lax.broadcasted_iota(jnp.int32, pairs.shape, 0) < length
                k, v = _unpack(jnp.where(live, pairs, jnp.uint32(0)))
                keys.append(k)
                values.append(v)

            # Include the few decode rows for alignment. Their final values
            # are supplied by the decode loop below.
            @pl.loop(0, tokens // q_block)
            def query_tile(b):
                start = b * q_block
                shape = (q_block * group, width)
                row = lax.broadcasted_iota(jnp.int32, shape, 0)
                col = lax.broadcasted_iota(jnp.int32, shape, 1)
                valid = col <= base + start + (row >> group_shift)
                for h in range(kv_heads):
                    q_part = queries[pl.ds(start, q_block), h, :, :]
                    result = _attention(
                        q_part.reshape(q_block * group, dim), keys[h], values[h], valid
                    )
                    output[pl.ds(start, q_block), h, :, :] = result.reshape(q_part.shape)

        if mixed:
            prefill_length = lens[1]
            # Short prefill fits in a single tile. For longer histories keep
            # the entire sequence resident across all its query blocks.
            prefetch(1, 3, jnp.where(prefill_length <= tile, 1, capacity // tile))

        @pl.loop(0, min(3, n_decode))
        def prime(i):
            prefetch_decode(i)

        if mixed:
            @pl.when(prefill_length <= tile)
            def short_prefill():
                prefill(prefill_length, tile)

            @pl.when(prefill_length > tile)
            def long_prefill():
                prefill(prefill_length, capacity)

        @pl.loop(0, n_decode)
        def process(i):
            @pl.when(i + 3 < n_decode)
            def advance():
                prefetch_decode(i + 3)

            length = lens[sequence(i)]
            # Static MXU widths, selected with the same rounding as the DMA.
            for width in range(tile, capacity + 1, tile):
                @pl.when((length > width - tile) & (length <= width))
                def bucket():
                    decode(i, length, width)

    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3,
            grid=(1,),
            in_specs=[pl.BlockSpec(), pl.BlockSpec(memory_space=pl.ANY)],
            out_specs=pl.BlockSpec(),
            scratch_shapes=[
                pltpu.VMEM((4, max_pages, page_size, combined, dim), kv_pages.dtype),
                pltpu.SemaphoreType.DMA((4,)),
            ],
        ),
        out_shape=jax.ShapeDtypeStruct(q_shape, q.dtype),
        interpret=pltpu.InterpretParams() if interpret else False,
        name="packed_paged_attention",
    )(kv_lens, page_indices, cu_q_lens, q.reshape(q_shape), kv_pages).reshape(q.shape)


def _small_attention(q, kv_pages, kv_lens, page_indices, cu_q_lens):
    tokens, heads, dim = q.shape
    kv_heads = kv_pages.shape[2] // 2
    group = heads // kv_heads
    rows = jnp.arange(tokens, dtype=jnp.int32)
    seq = jnp.sum(rows[:, None] >= cu_q_lens[None, 1:], axis=1)
    limit = kv_lens[seq] + rows - cu_q_lens[seq + 1]
    kv = kv_pages[page_indices[seq]].reshape(tokens, -1, kv_heads, 2, dim)
    q = q.reshape(tokens, kv_heads, group, dim)
    scores = jnp.einsum(
        "thgd,tlhd->thgl", q, kv[:, :, :, 0], preferred_element_type=jnp.float32
    )
    valid = jnp.arange(kv.shape[1])[None, :] <= limit[:, None]
    scores = jnp.where(valid[:, None, None, :], scores * (dim ** -0.5), _MASK)
    p = jax.nn.softmax(scores, axis=-1).astype(q.dtype)
    values = jnp.where(valid[:, :, None, None], kv[:, :, :, 1], 0)
    out = jnp.einsum(
        "thgl,tlhd->thgd", p, values, preferred_element_type=jnp.float32
    )
    return out.reshape(tokens, heads, dim).astype(q.dtype)


def run(q, kv_pages, kv_lens, page_indices, cu_q_lens, num_seqs):
    del num_seqs  # Every sequence is active.
    if page_indices.shape[1] * kv_pages.shape[1] < 128:
        return _small_attention(q, kv_pages, kv_lens, page_indices, cu_q_lens)
    return _paged_attention(q, kv_pages, kv_lens, page_indices, cu_q_lens)

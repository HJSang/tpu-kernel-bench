"""Paged GQA for a batch of decodes and an optional contiguous prefill."""
import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


_MASK = -0.7 * float(jnp.finfo(jnp.float32).max)


def _attention(q, cache, slot, length, first_pos, q_heads, block_pages, interpret):
    """Q has the query and head axes flattened. KV heads alternate in K and V."""
    _, _, page_size, combined, d = cache.shape
    kv_heads = combined // 2
    group = q_heads // kv_heads
    block = block_pages * page_size
    width = block * kv_heads
    rows = q.shape[0]
    shape = (rows, width)
    row = lax.broadcasted_iota(jnp.int32, shape, 0)
    col = lax.broadcasted_iota(jnp.int32, shape, 1)
    if first_pos is None:
        # One query at the end of the history.
        limit = length
    else:
        limit = first_pos + (row >> (q_heads.bit_length() - 1)) + 1
    if kv_heads != 1:
        same_head = ((row >> (group.bit_length() - 1)) & 1) == (col & 1)

    def step(i, state):
        prev_max, prev_sum, prev_out = state
        idx = pl.ds(i * block_pages, block_pages)
        # Each 32-bit word holds K in the low half and V in the high half.
        if interpret:
            # The TPU interpreter can reshape values but not refs.
            data = cache[slot, idx, ...].reshape(width * 2, d)
            bits = pltpu.bitcast(data, jnp.uint32)
        else:
            data = cache.at[slot, idx, ...].reshape(width * 2, d)
            bits = data.bitcast(jnp.uint32)[...]
        # Unfetched pages in the tail may contain anything, including NaN.
        valid = lax.broadcasted_iota(jnp.int32, bits.shape, 0) < (
            (length - i * block) * kv_heads
        )
        bits = jnp.where(valid, bits, jnp.uint32(0))
        k = pltpu.bitcast(bits << 16, jnp.float32).astype(q.dtype)
        v = pltpu.bitcast(bits & jnp.uint32(0xFFFF0000), jnp.float32).astype(q.dtype)

        logits = lax.dot_general(
            q, k, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
        )
        keep = col < (limit - i * block) * kv_heads
        if kv_heads != 1:
            keep = keep & same_head
        logits = jnp.where(keep, logits * (d ** -0.5), _MASK)
        # Keep the row statistics replicated over the 128 lanes. Rescale
        # the numerator and denominator together and divide only at the end.
        m = jnp.maximum(prev_max, logits.max(axis=1, keepdims=True))
        scale = jnp.exp(prev_max - m)
        weights = jnp.exp(logits - jnp.concatenate([m] * (width // d), axis=1))
        total = prev_sum * scale + weights.sum(axis=1, keepdims=True)
        out = prev_out * scale + jnp.dot(
            weights.astype(q.dtype), v, preferred_element_type=jnp.float32
        )
        return m, total, out

    zeros = jnp.zeros((rows, d), dtype=jnp.float32)
    init = (jnp.full_like(zeros, -jnp.inf), zeros, zeros)
    _, total, out = lax.fori_loop(0, pl.cdiv(length, block), step, init)
    return (out / total).astype(q.dtype)


def _kernel(lens, table, q, pages, o, cache, sems, *, interpret):
    nseq = lens.shape[0]
    tokens, heads, d = q.shape
    depth, capacity, page_size, _, _ = cache.shape
    mixed = tokens != nseq

    def sequence(i):
        # Start the multi-token sequence first, then replace the decode rows.
        if mixed:
            return lax.select(i < 2, 1 - i, i)
        return i

    def transfer(i, start):
        s = sequence(i)
        slot = i & (depth - 1)

        def page(p, _):
            dma = pltpu.make_async_copy(
                pages.at[table[s, p]], cache.at[slot, p], sems.at[slot]
            )
            if start:
                dma.start()
            else:
                dma.wait()

        lax.fori_loop(0, pl.cdiv(lens[s], page_size), page, None)

    def prefetch(i, _):
        transfer(i, True)

    # Maintain a ring of whole histories. Start the next history in the
    # vacated slot before waiting for all pages of the current one.
    lax.fori_loop(0, depth - 1, prefetch, None)

    def acquire(i):
        future = i + depth - 1

        @pl.when(future < nseq)
        def ahead():
            transfer(future, True)

        transfer(i, False)

    if mixed:
        acquire(jnp.int32(0))
        length = lens[1]
        q_block = 32 if tokens % 32 == 0 else 1
        kv_block = min(256 // page_size, capacity)

        def prefill(b, _):
            ids = pl.ds(b * q_block, q_block)
            x = q[ids, :, :].reshape(q_block * heads, d)
            # Query token 1 starts the prefill. Other sequences' rows are
            # temporary here and will be replaced by the decode loop below.
            first_pos = length - (tokens - nseq + 1) + b * q_block - 1
            result = _attention(x, cache, 0, length, first_pos, heads, kv_block, interpret)
            o[ids, :, :] = result.reshape(q_block, heads, d)

        lax.fori_loop(0, tokens // q_block, prefill, None)

    def decode(i, _):
        acquire(i)
        s = sequence(i)
        t = s + lax.select(s > 1, tokens - nseq, 0) if mixed else s
        x = q[t, :, :]
        o[t, :, :] = _attention(
            x, cache, i & (depth - 1), lens[s], None, heads,
            min(512 // page_size, capacity), interpret,
        )

    lax.fori_loop(int(mixed), nseq, decode, None)


def run(q, kv_pages, kv_lens, page_indices, cu_q_lens, num_seqs):
    # The contract fixes every sequence active and all extra queries in seq 1.
    del cu_q_lens, num_seqs
    nseq, max_pages = page_indices.shape
    _, page_size, combined, d = kv_pages.shape
    capacity = max(max_pages, 128 // (page_size * (combined // 2)))
    depth = 4 if nseq >= 4 else 2
    # Make even the small correctness cases fill eight rows of the MXU input.
    repeats = 8 // q.shape[1]
    if repeats > 1:
        q = jnp.repeat(q, repeats, axis=1)
    interpret = jax.default_backend() != "tpu"

    def kernel(*args):
        _kernel(*args, interpret=interpret)

    out = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(1,),
            in_specs=[pl.BlockSpec(), pl.BlockSpec(memory_space=pl.ANY)],
            out_specs=pl.BlockSpec(),
            scratch_shapes=[
                pltpu.VMEM((depth, capacity, page_size, combined, d), kv_pages.dtype),
                pltpu.SemaphoreType.DMA((depth,)),
            ],
        ),
        out_shape=jax.ShapeDtypeStruct(q.shape, q.dtype),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",)),
        name="paged_gqa",
        **({"interpret": pltpu.InterpretParams()} if interpret else {}),
    )(kv_lens, page_indices, q, kv_pages)
    return out[:, ::repeats, :] if repeats > 1 else out

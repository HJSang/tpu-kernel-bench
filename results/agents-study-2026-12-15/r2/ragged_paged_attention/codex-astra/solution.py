"""Paged attention specialized for short query groups on TPU."""
import contextlib

import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas.ops.tpu.ragged_paged_attention import kernel as rpa


_MASK = -0.7 * float(jnp.finfo(jnp.float32).max)
_PAGES_PER_TILE = 8


def _attend(q, pages, length):
    """Attend to a prefix, keeping the KV heads interleaved along N."""
    n_pages, page_size, combined, d = pages.shape
    n_kv = combined // 2
    # Neighboring bf16 K,V rows occupy the low and high halves of a word.
    # Keep rows ordered (token 0 head 0, token 0 head 1, token 1 head 0, ...).
    shape = (n_pages * page_size * combined, d)
    if jax.default_backend() == "tpu":
        pairs = pages.reshape(*shape).bitcast(jnp.uint32)[...]
    else:
        # InterpretParams cannot index reshaped refs. Emulate the identical
        # VMEM view by applying its transforms to the loaded array.
        pairs = pltpu.bitcast(pages[...].reshape(shape), jnp.uint32)
    k = pltpu.bitcast(pairs << 16, jnp.float32).astype(jnp.bfloat16)
    v = pltpu.bitcast(pairs & jnp.uint32(0xffff0000), jnp.float32).astype(jnp.bfloat16)

    scores = jnp.einsum("hd,nd->hn", q, k, preferred_element_type=jnp.float32)
    col = lax.broadcasted_iota(jnp.int32, scores.shape, 1)
    valid = col < length * n_kv
    if n_kv == 2:
        row = lax.broadcasted_iota(jnp.int32, scores.shape, 0)
        valid &= (col & 1) == (row >> 2)
    scores = scores * (d ** -0.5) + jnp.where(valid, 0.0, _MASK)
    weights = jnp.exp(scores - jnp.max(scores, axis=1, keepdims=True))
    total = jnp.sum(weights, axis=1, keepdims=True)
    acc = jnp.dot(weights.astype(jnp.bfloat16), v, preferred_element_type=jnp.float32)
    return (acc / total).astype(q.dtype)


def _decode_kernel(lengths, table, q, cache, out, buffers, sems):
    batch = q.shape[0]
    depth, max_pages, page_size = buffers.shape[:3]
    tile = _PAGES_PER_TILE

    def prefetch(i):
        slot = i & (depth - 1)
        length = lengths[i]

        def copy_tile(start):
            for p in range(start, start + tile):
                idx = table[i, p]
                pltpu.make_async_copy(cache.at[idx], buffers.at[slot, p],
                                      sems.at[slot]).start()

        copy_tile(0)
        for start in range(tile, max_pages, tile):
            pl.when(length > start * page_size)(lambda start=start: copy_tile(start))

    def step(i, _):
        # Reuse a slot only after its previous sequence has been consumed.
        future = i + depth - 1
        pl.when(future < batch)(lambda: prefetch(future))
        slot = i & (depth - 1)
        length = lengths[i]

        def consume(count):
            pages = buffers.at[slot, :count]
            # One wait for the sum of all the page DMAs on this semaphore.
            pltpu.make_async_copy(pages, pages, sems.at[slot]).wait()
            out[i, :, :] = _attend(q[i, :, :], pages, length)

        def dispatch(lo, hi):
            if lo == hi:
                consume(lo * tile)
            else:
                mid = (lo + hi) // 2
                lax.cond(length <= mid * tile * page_size,
                         lambda: dispatch(lo, mid),
                         lambda: dispatch(mid + 1, hi))

        dispatch(1, max_pages // tile)

    lax.fori_loop(0, depth - 1, lambda i, _: prefetch(i), None)
    lax.fori_loop(0, batch, step, None)


def _decode(q, kv_pages, kv_lens, page_indices):
    # Fill a sublane tile for the small shapes. Extra copies of pages only
    # supply padding and are excluded from the softmax by the length mask.
    copies = 8 // q.shape[1]
    if copies > 1:
        q = jnp.repeat(q, copies, axis=1)
    if page_indices.shape[1] < _PAGES_PER_TILE:
        page_indices = jnp.tile(page_indices, (1, _PAGES_PER_TILE // page_indices.shape[1]))
    depth = 4 if q.shape[0] >= 4 else 2
    buf_shape = (depth, page_indices.shape[1], *kv_pages.shape[1:])
    call = pl.pallas_call(
        _decode_kernel,
        out_shape=jax.ShapeDtypeStruct(q.shape, q.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2, grid=(1,),
            in_specs=[pl.BlockSpec(), pl.BlockSpec(memory_space=pl.ANY)],
            out_specs=pl.BlockSpec(),
            scratch_shapes=[pltpu.VMEM(buf_shape, kv_pages.dtype),
                            pltpu.SemaphoreType.DMA((depth,))],
        ),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",)),
        **({} if jax.default_backend() == "tpu" else {"interpret": pltpu.InterpretParams()}),
    )
    out = call(kv_lens, page_indices, q, kv_pages)
    return out[:, ::copies, :]


def run(q, kv_pages, kv_lens, page_indices, cu_q_lens, num_seqs):
    if q.shape[0] == kv_lens.shape[0]:
        # All sequences active, one right-aligned query per sequence.
        return _decode(q, kv_pages, kv_lens, page_indices)
    if q.shape[0] < 32:
        # Turn each query into an independent decode with a shorter prefix.
        t = jnp.arange(q.shape[0], dtype=jnp.int32)
        seq = jnp.sum(t[:, None] >= cu_q_lens[None, 1:], axis=1, dtype=jnp.int32)
        lengths = kv_lens[seq] - (cu_q_lens[seq + 1] - 1 - t)
        return _decode(q, kv_pages, lengths, page_indices[seq])

    # Reuse the upstream kernel for multi-block prefill. Specify the v7x
    # default blocks directly so no device lookup is needed for lowering.
    ctx = (contextlib.nullcontext() if jax.default_backend() == "tpu"
           else pltpu.force_tpu_interpret_mode())
    with ctx:
        return rpa.ragged_paged_attention(
            q, kv_pages, kv_lens, page_indices, cu_q_lens, num_seqs,
            sm_scale=q.shape[-1] ** -0.5,
            num_kv_pages_per_block=page_indices.shape[1], num_queries_per_block=32,
        )

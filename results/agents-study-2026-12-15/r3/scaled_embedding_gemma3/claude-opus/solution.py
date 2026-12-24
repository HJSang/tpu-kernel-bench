"""Gemma3 scaled embedding: Pallas row-gather with a ring of manual row DMAs, scaled into pipelined output blocks."""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

SCALE = 73.5


def _kernel(ids_ref, emb_ref, o_ref, buf, sem, *, chunk, nslots, nchunks):
    i = pl.program_id(0)

    def row_copy(c, slot, r):
        tok = ids_ref[c * chunk + r]
        return pltpu.make_async_copy(emb_ref.at[pl.ds(tok, 1)], buf.at[slot, pl.ds(r, 1)], sem.at[slot])

    def start_chunk(c, slot):
        def body(r, carry):
            row_copy(c, slot, r).start()
            return carry
        jax.lax.fori_loop(0, chunk, body, 0, unroll=min(chunk, 8))

    def wait_chunk(slot):
        def body(r, carry):
            pltpu.make_async_copy(emb_ref.at[pl.ds(0, 1)], buf.at[slot, pl.ds(r, 1)], sem.at[slot]).wait()
            return carry
        jax.lax.fori_loop(0, chunk, body, 0, unroll=min(chunk, 8))

    if nchunks <= nslots:
        @pl.when(i == 0)
        def _():
            for c in range(nchunks):
                start_chunk(c, c)
        slot = i
    else:
        look = nslots - 1

        @pl.when(i == 0)
        def _():
            for c in range(look):
                start_chunk(c, c)

        nxt = i + look

        @pl.when(nxt < nchunks)
        def _():
            start_chunk(nxt, nxt % nslots)

        slot = i % nslots

    wait_chunk(slot)
    o_ref[...] = buf[slot] * jnp.asarray(SCALE, dtype=o_ref.dtype)


def _pick(tokens):
    if tokens % 8 != 0 or tokens <= 32:
        return tokens, 1  # chunk == full token dim
    if tokens <= 256:
        chunk = 16 if tokens % 16 == 0 else 8
        return chunk, 8
    for chunk in (128, 64, 32, 16, 8):
        if tokens % chunk == 0:
            return chunk, 6
    return 8, 6


def run(embedding, ids):
    tokens = ids.shape[0]
    vocab, hidden = embedding.shape
    chunk, nslots = _pick(tokens)
    nchunks = tokens // chunk
    nslots = min(nslots, nchunks) if nchunks <= nslots else nslots
    ids = ids.astype(jnp.int32)
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    buf_bytes = nslots * chunk * hidden * embedding.dtype.itemsize
    out_bytes = 2 * chunk * hidden * embedding.dtype.itemsize
    vmem = int(min(60 << 20, max(32 << 20, buf_bytes + out_bytes + (8 << 20))))
    kernel = functools.partial(_kernel, chunk=chunk, nslots=nslots, nchunks=nchunks)
    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(nchunks,),
            in_specs=[pl.BlockSpec(memory_space=pl.ANY)],
            out_specs=pl.BlockSpec((chunk, hidden), lambda i, ids_ref: (i, 0)),
            scratch_shapes=[
                pltpu.VMEM((nslots, chunk, hidden), embedding.dtype),
                pltpu.SemaphoreType.DMA((nslots,)),
            ],
        ),
        out_shape=jax.ShapeDtypeStruct((tokens, hidden), embedding.dtype),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",), vmem_limit_bytes=vmem),
        **kwargs,
    )(ids, embedding)

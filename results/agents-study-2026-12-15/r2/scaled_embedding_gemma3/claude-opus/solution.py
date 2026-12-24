"""Gemma3 scaled embedding: Pallas row-gather via per-row DMAs, multi-buffered, scaled in VMEM."""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

SCALE = 73.5


def _kernel(ids_ref, emb_hbm, out_ref, buf, sem, *, tb, nbuf, nblocks):
    i = pl.program_id(0)

    def start_block(b):
        slot = b % nbuf
        base = b * tb

        def body(r, c):
            row = ids_ref[base + r]
            pltpu.make_async_copy(
                emb_hbm.at[pl.ds(row, 1)], buf.at[slot, pl.ds(r, 1)], sem.at[slot]
            ).start()
            return c

        jax.lax.fori_loop(0, tb, body, 0, unroll=8)

    @pl.when(i == 0)
    def _():
        for b in range(min(nbuf - 1, nblocks)):
            start_block(b)

    nxt = i + (nbuf - 1)

    @pl.when(nxt < nblocks)
    def _():
        start_block(nxt)

    slot = i % nbuf

    # One wait for the whole slot: the tb row copies all signal sem[slot] and together
    # transfer exactly buf[slot]'s bytes (same pattern as Pallas paged_attention).
    pltpu.make_async_copy(buf.at[slot], buf.at[slot], sem.at[slot]).wait()

    x = buf[slot]
    out_ref[...] = (x.astype(jnp.float32) * SCALE).astype(out_ref.dtype)


def _choose(tokens):
    if tokens <= 64:
        tb = 16 if tokens >= 32 else ((tokens + 7) // 8) * 8
    elif tokens < 2048:
        tb = 64
    else:
        tb = 256
    nblocks = (tokens + tb - 1) // tb
    nbuf = max(2, min(4 if nblocks <= 4 else 3, nblocks))
    return tb, nblocks, nbuf


def run(embedding, ids):
    vocab, hidden = embedding.shape
    tokens = ids.shape[0]
    tb, nblocks, nbuf = _choose(tokens)
    padded = nblocks * tb
    ids_p = ids.astype(jnp.int32)
    if padded != tokens:
        ids_p = jnp.pad(ids_p, (0, padded - tokens))

    kernel = functools.partial(_kernel, tb=tb, nbuf=nbuf, nblocks=nblocks)
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()

    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((tokens, hidden), embedding.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(nblocks,),
            in_specs=[pl.BlockSpec(memory_space=pl.ANY)],
            out_specs=pl.BlockSpec((tb, hidden), lambda i, ids_ref: (i, 0)),
            scratch_shapes=[
                pltpu.VMEM((nbuf, tb, hidden), embedding.dtype),
                pltpu.SemaphoreType.DMA((nbuf,)),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=48 * 1024 * 1024,
        ),
        **kwargs,
    )(ids_p, embedding)

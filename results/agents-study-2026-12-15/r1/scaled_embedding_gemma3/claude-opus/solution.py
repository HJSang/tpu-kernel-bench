"""Gemma3 scaled embedding: Pallas DMA row-gather (HBM -> VMEM), scale by bf16(73.5), pipelined writeback."""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

SCALE = 73.5
_UNROLL = 8


def _kernel(ids_ref, emb_hbm, out_ref, buf, sem, *, rows, nblocks, vocab):
    i = pl.program_id(0)

    def start_block(b, slot):
        base = b * rows

        def body(r, c):
            idx = ids_ref[base + r]
            idx = jnp.minimum(jnp.maximum(idx, 0), vocab - 1)
            pltpu.make_async_copy(emb_hbm.at[pl.ds(idx, 1)], buf.at[slot, pl.ds(r, 1)], sem.at[slot]).start()
            return c

        jax.lax.fori_loop(0, rows, body, 0, unroll=min(_UNROLL, rows))

    def wait_block(slot):
        # One wait per row copy, each with a descriptor of the same (1, hidden) shape as the copy.
        def body(r, c):
            pltpu.make_async_copy(emb_hbm.at[pl.ds(0, 1)], buf.at[slot, pl.ds(r, 1)], sem.at[slot]).wait()
            return c

        jax.lax.fori_loop(0, rows, body, 0, unroll=min(_UNROLL, rows))

    @pl.when(i == 0)
    def _():
        start_block(0, 0)

    slot = i % 2
    if nblocks > 1:
        @pl.when(i + 1 < nblocks)
        def _():
            start_block(i + 1, 1 - slot)

    wait_block(slot)
    # bf16 * bf16(73.5): the exact product fits in f32, so a correctly rounded bf16 multiply equals HF's.
    out_ref[...] = buf[slot] * jnp.asarray(SCALE, dtype=out_ref.dtype)


def _pick_rows(tokens):
    if tokens <= 128:
        return tokens
    for r in (256, 128, 64, 32, 16, 8):
        if tokens % r == 0:
            return r
    return None


def run(embedding, ids):
    vocab, hidden = embedding.shape
    tokens = ids.shape[0]
    rows = _pick_rows(tokens)
    if rows is None:
        return embedding[ids] * jnp.asarray(SCALE, dtype=jnp.bfloat16)
    nblocks = tokens // rows
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    kernel = functools.partial(_kernel, rows=rows, nblocks=nblocks, vocab=vocab)
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((tokens, hidden), embedding.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(nblocks,),
            in_specs=[pl.BlockSpec(memory_space=pl.ANY)],
            out_specs=pl.BlockSpec((rows, hidden), lambda i, ids_ref: (i, 0)),
            scratch_shapes=[
                pltpu.VMEM((2, rows, hidden), embedding.dtype),
                pltpu.SemaphoreType.DMA((2,)),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=48 * 1024 * 1024,
        ),
        **kwargs,
    )(ids.astype(jnp.int32), embedding)

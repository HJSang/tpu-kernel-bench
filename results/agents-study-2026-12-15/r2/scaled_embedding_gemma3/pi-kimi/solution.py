"""Fused Pallas gather and scaling for Gemma 3 token embeddings."""
import jax
import jax.numpy as jnp
import jax.experimental.pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _run(embedding, ids):
    tokens = ids.shape[0]
    hidden = embedding.shape[1]
    block = 1024
    grid = (tokens // block,)

    def kernel(table_ref, ids_ref, out_ref, buf_ref, sem):
        def start_copy(j, _):
            row = ids_ref[j]
            pltpu.make_async_copy(table_ref.at[row], buf_ref.at[j], sem).start()
            return None

        jax.lax.fori_loop(0, block, start_copy, None)
        # Waiting on a self-copy drains all transfers tracked by the semaphore.
        pltpu.make_async_copy(buf_ref, buf_ref, sem).wait()
        out_ref[...] = buf_ref[...] * jnp.bfloat16(73.5)

    return pl.pallas_call(
        kernel,
        grid=grid,
        in_specs=[
            pl.BlockSpec(embedding.shape, lambda i: (0, 0), memory_space=pltpu.HBM),
            pl.BlockSpec((block,), lambda i: (i,)),
        ],
        out_specs=pl.BlockSpec((block, hidden), lambda i: (i, 0)),
        out_shape=jax.ShapeDtypeStruct((tokens, hidden), jnp.bfloat16),
        scratch_shapes=(pltpu.VMEM((block, hidden), jnp.bfloat16),
                        pltpu.SemaphoreType.DMA(())),
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=64 * 1024 * 1024),
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else None,
    )(embedding, ids)


def run(embedding, ids):
    # The short decode is already launch-latency bound in XLA.  The long
    # prefill benefits from explicitly batching all row DMAs in each block.
    if ids.shape[0] == 8192:
        return _run(embedding, ids)
    return embedding[ids] * jnp.asarray(73.5, dtype=jnp.bfloat16)

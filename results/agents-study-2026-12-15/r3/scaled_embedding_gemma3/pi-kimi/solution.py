import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _kernel(embedding_ref, ids_ref, out_ref, buffer_ref, sem_ref):
    rows = out_ref.shape[0]
    start = pl.program_id(0) * rows
    copies = [
        pltpu.make_async_copy(
            embedding_ref.at[ids_ref[start + i]], buffer_ref.at[i], sem_ref
        )
        for i in range(rows)
    ]
    for copy in copies:
        copy.start()
    for copy in copies:
        copy.wait()
    out_ref[...] = buffer_ref[...] * jnp.asarray(73.5, dtype=jnp.bfloat16)


def _pallas_run(embedding, ids, rows):
    tokens, hidden = ids.shape[0], embedding.shape[1]
    grid = (tokens // rows,)
    interpret = None if jax.default_backend() == "tpu" else pltpu.InterpretParams()
    return pl.pallas_call(
        _kernel,
        out_shape=jax.ShapeDtypeStruct((tokens, hidden), embedding.dtype),
        grid=grid,
        in_specs=(
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.VMEM),
        ),
        out_specs=pl.BlockSpec((rows, hidden), lambda p: (p, 0)),
        scratch_shapes=(
            pltpu.VMEM((rows, hidden), embedding.dtype),
            pltpu.SemaphoreType.DMA(()),
        ),
        interpret=interpret,
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=64 * 1024 * 1024),
    )(embedding, ids)


def run(embedding, ids):
    if ids.shape[0] == 8192:
        return _pallas_run(embedding, ids, 1024)
    return embedding[ids] * jnp.asarray(73.5, dtype=jnp.bfloat16)

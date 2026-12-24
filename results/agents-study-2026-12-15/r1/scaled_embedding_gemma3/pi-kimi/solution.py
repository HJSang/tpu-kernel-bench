import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _kernel(embedding_ref, ids_ref, out_ref, sem, block, tokens):
    copies = [
        pltpu.async_copy(
            embedding_ref.at[
                jax.lax.select(pl.program_id(0) * block + i < tokens, ids_ref[i], 0)
            ],
            out_ref.at[i],
            sem,
        )
        for i in range(block)
    ]
    for copy in copies:
        copy.wait()
    out_ref[...] = out_ref[...] * jnp.bfloat16(73.5)


def run(embedding, ids):
    tokens, hidden = ids.shape[0], embedding.shape[1]
    if tokens < 128:
        return embedding[ids] * jnp.asarray(73.5, dtype=jnp.bfloat16)
    block = 128
    grid = ((tokens + block - 1) // block,)

    def index_map(i):
        return (i,)

    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        functools.partial(_kernel, block=block, tokens=tokens),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=grid,
            in_specs=[
                pl.BlockSpec(memory_space=pl.ANY),
                pl.BlockSpec((block,), index_map),
            ],
            out_specs=pl.BlockSpec((block, hidden), lambda i: (i, 0)),
            scratch_shapes=[pltpu.SemaphoreType.DMA],
        ),
        out_shape=jax.ShapeDtypeStruct((tokens, hidden), embedding.dtype),
        **kwargs,
    )(embedding, ids)

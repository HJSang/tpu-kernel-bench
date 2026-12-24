"""Bias-free bf16 projection with a streaming kernel for Llama decode."""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _decode(x, w):
    m, k = x.shape
    n = w.shape[1]
    # Each step streams 4 MiB of contiguous weights across all output columns.
    block_k = 512
    steps = k // block_k

    def kernel(x_tile, w_tile, out, acc):
        i = pl.program_id(0)

        @pl.when(i == 0)
        def clear():
            acc[...] = jnp.zeros(acc.shape, jnp.float32)

        acc[...] += jnp.dot(x_tile[...], w_tile[...], preferred_element_type=jnp.float32)

        @pl.when(i == steps - 1)
        def finish():
            out[...] = acc[...].astype(jnp.bfloat16)

    # Let the same pipeline fetch both inputs, avoiding a separate copy of x
    # into VMEM before the weight transfers begin.
    x = pltpu.with_memory_space_constraint(x, pltpu.HBM)
    return pl.pallas_call(
        kernel,
        grid=(steps,),
        in_specs=[
            pl.BlockSpec((m, block_k), lambda i: (0, i)),
            pl.BlockSpec((block_k, n), lambda i: (i, 0)),
        ],
        out_specs=pl.BlockSpec((m, n), lambda i: (0, 0)),
        out_shape=jax.ShapeDtypeStruct((m, n), jnp.bfloat16),
        scratch_shapes=[pltpu.VMEM((m, n), jnp.float32)],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",)),
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else False,
        name="linear_decode",
    )(x, w)


def run(x, w):
    if x.shape == (64, 4096) and w.shape == (4096, 4096):
        return _decode(x, w)
    return jnp.dot(x, w, preferred_element_type=jnp.float32).astype(jnp.bfloat16)

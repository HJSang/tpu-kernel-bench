"""Bias-free bf16 projection with a streaming kernel for Llama decode."""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _decode(x, w):
    m, k = x.shape
    n = w.shape[1]
    block_k = 512

    def kernel(x_ref, w_ref, out_ref, acc_ref):
        i = pl.program_id(0)

        @pl.when(i == 0)
        def init():
            acc_ref[...] = jnp.zeros((m, n), jnp.float32)

        a = x_ref[:, pl.ds(i * block_k, block_k)]
        acc = acc_ref[...] + jnp.dot(a, w_ref[...], preferred_element_type=jnp.float32)
        acc_ref[...] = acc
        # The output window stays fixed. Only its last value goes to HBM.
        # Packing alongside each dot keeps the final iteration branch-free.
        out_ref[...] = acc.astype(jnp.bfloat16)

    # Keep x resident and double-buffer contiguous, full-width slabs of w.
    return pl.pallas_call(
        kernel,
        grid=(k // block_k,),
        in_specs=[
            pl.BlockSpec(),
            pl.BlockSpec((block_k, n), lambda i: (i, 0)),
        ],
        out_specs=pl.BlockSpec(),
        out_shape=jax.ShapeDtypeStruct((m, n), jnp.bfloat16),
        scratch_shapes=[pltpu.VMEM((m, n), jnp.float32)],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",)),
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else False,
    )(x, w)


def run(x, w):
    if x.shape == (64, 4096) and w.shape == (4096, 4096):
        return _decode(x, w)
    return jnp.dot(x, w, preferred_element_type=jnp.float32).astype(jnp.bfloat16)

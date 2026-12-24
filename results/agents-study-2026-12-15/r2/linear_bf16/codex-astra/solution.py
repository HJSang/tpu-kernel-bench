"""Bias-free bf16 projection with a streaming TPU kernel for Llama decode."""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _decode(x, w):
    rows, k = x.shape
    n = w.shape[1]
    block_k = 1024
    steps = k // block_k

    def kernel(x_ref, w_ref, out_ref, acc_ref):
        i = pl.program_id(0)

        @pl.when(i == 0)
        def init():
            acc_ref[...] = jnp.zeros((rows, n), jnp.float32)

        lhs = x_ref[:, pl.ds(i * block_k, block_k)]
        acc_ref[...] += jnp.dot(lhs, w_ref[...], preferred_element_type=jnp.float32)

        @pl.when(i == steps - 1)
        def finish():
            out_ref[...] = acc_ref[...].astype(jnp.bfloat16)

    # Keep x and the entire output stationary. Each weight block spans all
    # columns, so the double-buffered DMA reads contiguous runs from HBM.
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((rows, n), jnp.bfloat16),
        grid=(steps,),
        in_specs=[
            pl.BlockSpec(),
            pl.BlockSpec((block_k, n), lambda i: (i, 0)),
        ],
        out_specs=pl.BlockSpec(),
        scratch_shapes=[pltpu.VMEM((rows, n), jnp.float32)],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",)),
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else False,
    )(x, w)


def run(x, w):
    if x.shape == (64, 4096) and w.shape == (4096, 4096):
        return _decode(x, w)
    return jnp.dot(x, w, preferred_element_type=jnp.float32).astype(jnp.bfloat16)

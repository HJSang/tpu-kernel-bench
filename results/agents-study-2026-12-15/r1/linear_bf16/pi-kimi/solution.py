"""BF16 linear layers, with a weight-streaming Pallas path for decode."""
import functools
import math

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _decode_kernel(x_ref, w_ref, out_ref, acc_ref, *, k_steps, block_k):
    acc_ref[...] = jnp.zeros(acc_ref.shape, jnp.float32)

    def body(x_block, w_block):
        acc_ref[...] += jnp.dot(
            x_block[...], w_block[...], preferred_element_type=jnp.float32
        )

    n = pl.program_id(0)
    pltpu.emit_pipeline(
        body,
        grid=(k_steps,),
        in_specs=[
            pl.BlockSpec((x_ref.shape[0], block_k), lambda k: (0, k)),
            pl.BlockSpec((block_k, out_ref.shape[1]), lambda k: (k, n)),
        ],
    )(x_ref, w_ref)
    out_ref[...] = acc_ref[...].astype(jnp.bfloat16)


@functools.partial(jax.jit, static_argnames=("block_n", "block_k"))
def _decode_matmul(x, w, *, block_n=4096, block_k=512):
    rows, fan_in = x.shape
    fan_out = w.shape[1]
    k_steps = fan_in // block_k
    grid = (math.ceil(fan_out / block_n),)

    def kernel(x_ref, w_ref, out_ref, acc_ref):
        _decode_kernel(
            x_ref, w_ref, out_ref, acc_ref,
            k_steps=k_steps, block_k=block_k,
        )

    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((rows, fan_out), jnp.bfloat16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            in_specs=[
                pl.BlockSpec(
                    (rows, fan_in), lambda n: (0, 0), memory_space=pltpu.HBM
                ),
                pl.BlockSpec(
                    (fan_in, fan_out), lambda n: (0, 0), memory_space=pltpu.HBM
                ),
            ],
            out_specs=pl.BlockSpec((rows, block_n), lambda n: (0, n)),
            grid=grid,
            scratch_shapes=[pltpu.VMEM((rows, block_n), jnp.float32)],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=64 * 1024 * 1024,
        ),
        interpret=(False if jax.default_backend() == "tpu"
                   else pltpu.InterpretParams()),
    )(x, w)


def run(x, w):
    rows, fan_in = x.shape
    fan_out = w.shape[1]
    if rows == 64 and fan_in % 512 == 0 and fan_out % 128 == 0:
        block_n = 8192 if fan_out > 4096 else 4096
        return _decode_matmul(x, w, block_n=block_n, block_k=512)
    return jnp.dot(x, w, preferred_element_type=jnp.float32).astype(jnp.bfloat16)

"""BF16 linear layer; Pallas weight streaming for small-row decode shapes."""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _decode_kernel(x_ref, w_ref, out_ref, acc_ref):
    k = pl.program_id(1)

    @pl.when(k == 0)
    def _init():
        acc_ref[...] = jnp.zeros_like(acc_ref)

    acc_ref[...] += jnp.dot(
        x_ref[...], w_ref[...], preferred_element_type=jnp.float32
    )

    @pl.when(k == pl.num_programs(1) - 1)
    def _store():
        out_ref[...] = acc_ref[...].astype(jnp.bfloat16)


def _decode(x, w, block_n=4096, block_k=512):
    m, k = x.shape
    n = w.shape[1]
    grid = ((n + block_n - 1) // block_n, k // block_k)
    return pl.pallas_call(
        _decode_kernel,
        out_shape=jax.ShapeDtypeStruct((m, n), jnp.bfloat16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            in_specs=[
                pl.BlockSpec((m, block_k), lambda i, j: (0, j)),
                pl.BlockSpec((block_k, block_n), lambda i, j: (j, i)),
            ],
            out_specs=pl.BlockSpec((m, block_n), lambda i, j: (0, i)),
            grid=grid,
            scratch_shapes=[pltpu.VMEM((m, block_n), jnp.float32)],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "arbitrary")
        ),
        interpret=(pltpu.InterpretParams() if jax.default_backend() != "tpu" else None),
    )(x, w)


def run(x, w):
    # The large-row GEMMs are MXU-bound and XLA's library matmul is excellent.
    # For decode, this kernel avoids any materialized FP32 result and streams
    # each weight exactly once in wide contiguous column panels.
    if x.shape == (64, 4096) and w.shape == (4096, 4096):
        return _decode(x, w)
    return jnp.dot(x, w, preferred_element_type=jnp.float32).astype(jnp.bfloat16)

"""bf16 linear layer; a streamed-weight Pallas GEMM for the small-row decode case."""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _decode_kernel(x_ref, w_ref, out_ref, acc_ref):
    k = pl.program_id(2)

    @pl.when(k == 0)
    def _init():
        acc_ref[...] = jnp.zeros_like(acc_ref)

    acc_ref[...] += jnp.dot(x_ref[...], w_ref[...],
                            preferred_element_type=jnp.float32)

    @pl.when(k == 3)
    def _store():
        out_ref[...] = acc_ref[...].astype(jnp.bfloat16)


def _decode(x, w):
    # One row tile means every weight is fetched exactly once.  The reduction
    # grid is pipelined, while independent output-column tiles are parallel.
    return pl.pallas_call(
        _decode_kernel,
        out_shape=jax.ShapeDtypeStruct((64, 4096), jnp.bfloat16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            in_specs=[
                pl.BlockSpec((64, 1024), lambda i, j, k: (i, k)),
                pl.BlockSpec((1024, 4096), lambda i, j, k: (k, j)),
            ],
            out_specs=pl.BlockSpec((64, 4096), lambda i, j, k: (i, j)),
            grid=(1, 1, 4),
            scratch_shapes=[pltpu.VMEM((64, 4096), jnp.float32)],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "arbitrary")),
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else None,
    )(x, w)


def run(x, w):
    if x.shape == (64, 4096) and w.shape == (4096, 4096):
        return _decode(x, w)
    return jnp.dot(x, w, preferred_element_type=jnp.float32).astype(jnp.bfloat16)

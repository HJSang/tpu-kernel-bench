"""Bias-free bf16 linear: float32 accumulate.

The big prefill shapes are already at the MXU ceiling under plain XLA, so they keep
the jnp.dot path.  The 64-row decode o_proj (4096 -> 4096) is pure weight streaming
and XLA leaves ~30% of HBM bandwidth on the table there (short kernel, few output
tiles, shallow prefetch).  For that shape we use a Pallas matmul whose weight tile
is large enough (BK x BN x 2 bytes) that a single double-buffered DMA stream keeps
HBM busy for the whole kernel.
"""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _pallas_mm(x, w, bm, bn, bk):
    m, k = x.shape
    n = w.shape[1]
    k_last = k // bk - 1
    grid = (m // bm, n // bn, k // bk)

    def _mm_kernel(x_tile, w_tile, o_tile, acc):
        @pl.when(pl.program_id(2) == 0)
        def _init():
            acc[...] = jnp.zeros_like(acc)

        acc[...] = acc[...] + jnp.dot(
            x_tile[...], w_tile[...], preferred_element_type=jnp.float32
        )

        @pl.when(pl.program_id(2) == k_last)
        def _store():
            o_tile[...] = acc[...].astype(o_tile.dtype)

    on_tpu = jax.default_backend() == "tpu"
    return pl.pallas_call(
        _mm_kernel,
        out_shape=jax.ShapeDtypeStruct((m, n), jnp.bfloat16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            in_specs=[
                pl.BlockSpec(
                    (bm, bk), lambda i, j, kk: (i, kk), pipeline_mode=pl.Buffered(2)
                ),
                pl.BlockSpec(
                    (bk, bn), lambda i, j, kk: (kk, j), pipeline_mode=pl.Buffered(2)
                ),
            ],
            out_specs=pl.BlockSpec((bm, bn), lambda i, j, kk: (i, j)),
            grid=grid,
            scratch_shapes=[pltpu.VMEM((bm, bn), jnp.float32)],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "arbitrary"),
        ),
        **({} if on_tpu else {"interpret": pltpu.InterpretParams()}),
    )(x, w)


def run(x, w):
    rows, fan_in = x.shape
    fan_out = w.shape[1]
    if (rows, fan_in, fan_out) == (64, 4096, 4096):
        return _pallas_mm(x, w, 64, 2048, 1024)
    return jnp.dot(x, w, preferred_element_type=jnp.float32).astype(jnp.bfloat16)

"""Residual add and Llama RMSNorm for a single TPU TensorCore."""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _prefill(residual, x, weight, **options):
    rows, hidden = residual.shape
    block_rows = 128
    compute_rows = 32

    def normalize(r_ref, x_ref, out_ref, h_ref, w_ref):
        w = w_ref[...]

        def group(i, _):
            sl = pl.dslice(i * compute_rows, compute_rows)
            h = r_ref[sl, :] + x_ref[sl, :]
            h_ref[sl, :] = h

            # Reduce across complete rows, using the rounded residual for both
            # the sum of squares and the scaling operation.
            f = h.astype(jnp.float32)
            ss = jnp.sum(f * f, axis=-1, keepdims=True)
            scale = jax.lax.rsqrt(ss * (1.0 / hidden) + 1e-5)
            out_ref[sl, :] = (f * scale).astype(jnp.bfloat16) * w[None, :]

        jax.lax.fori_loop(0, block_rows // compute_rows, group, None)

    # Four 1 MiB slots per matrix let the DMA pipeline run ahead of the
    # compute loop. The weight vector stays in VMEM across all blocks.
    block = pl.BlockSpec(
        (block_rows, hidden), lambda i: (i, 0), pipeline_mode=pl.Buffered(4)
    )

    def kernel(r_ref, x_ref, w_ref, out_ref, h_ref):
        pipeline = pltpu.emit_pipeline(
            normalize,
            grid=(rows // block_rows,),
            in_specs=(block, block),
            out_specs=(block, block),
            trace_scopes=False,
        )
        pipeline(r_ref, x_ref, out_ref, h_ref, scratches=(w_ref,))

    matrix = pl.BlockSpec(memory_space=pltpu.HBM)
    result = jax.ShapeDtypeStruct(residual.shape, residual.dtype)
    return pl.pallas_call(
        kernel,
        out_shape=(result, result),
        in_specs=(matrix, matrix, pl.BlockSpec()),
        out_specs=(matrix, matrix),
        **options,
    )(residual, x, weight)


def run(residual, x, weight):
    rows, hidden = residual.shape
    if hidden == 4096 and rows >= 512 and rows % 128 == 0:
        if jax.default_backend() == "tpu":
            return _prefill(residual, x, weight)
        # emit_pipeline queries the device tiling even in interpret mode.
        device = jax.sharding.AbstractDevice(
            device_kind="TPU7x", num_cores=1, platform="tpu"
        )
        mesh = jax.sharding.AbstractMesh((1,), ("x",), abstract_device=device)
        with jax.sharding.use_abstract_mesh(mesh):
            return _prefill(residual, x, weight, interpret=pltpu.InterpretParams())

    # XLA already keeps the small decode residual in VMEM.
    h = (residual + x).astype(jnp.bfloat16)
    f = h.astype(jnp.float32)
    scale = jax.lax.rsqrt(jnp.mean(f * f, axis=-1, keepdims=True) + 1e-5)
    return weight * (f * scale).astype(jnp.bfloat16), h

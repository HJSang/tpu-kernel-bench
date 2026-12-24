"""Fused residual update and Llama RMSNorm for TPU v7x."""

import contextlib

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _prefill(residual, x, weight, *, block_groups=16, step_groups=4):
    # Keep the physical (8, 128) tiling in both HBM and pipeline buffers.
    rows, width = x.shape
    shape = (rows // 8, 8, width)
    tile = pl.BlockSpec(
        (block_groups, 8, width),
        lambda i: (i, 0, 0),
        pipeline_mode=pl.Buffered(4),
    )

    def kernel(residual_hbm, x_hbm, weight_ref, out_hbm, h_hbm):
        w = weight_ref[...]

        def block(residual_ref, x_ref, out_ref, h_ref):
            # Use smaller groups of rows for the vector reduction while
            # transferring large contiguous blocks through the pipeline.
            def step(i, _):
                idx = pl.ds(i * step_groups, step_groups)
                h = residual_ref[idx, :, :] + x_ref[idx, :, :]
                h_ref[idx, :, :] = h
                hf = h.astype(jnp.float32)
                ss = jnp.sum(hf * hf, axis=-1, keepdims=True)
                inv = jax.lax.rsqrt(ss * (1.0 / width) + 1e-5)
                normalized = (hf * inv).astype(jnp.bfloat16)
                out_ref[idx, :, :] = normalized * w

            jax.lax.fori_loop(0, block_groups // step_groups, step, None)

        pltpu.emit_pipeline(
            block,
            grid=(shape[0] // block_groups,),
            in_specs=(tile, tile),
            out_specs=(tile, tile),
        )(residual_hbm, x_hbm, out_hbm, h_hbm)

    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    weight_spec = pl.BlockSpec(memory_space=pltpu.VMEM)
    output = jax.ShapeDtypeStruct(shape, x.dtype)
    options = {}
    context = contextlib.nullcontext()
    if jax.default_backend() != "tpu":
        # emit_pipeline also needs the target's DMA tiling in interpret mode.
        device = jax.sharding.AbstractDevice("TPU7x", 1, "tpu")
        mesh = jax.sharding.AbstractMesh((), (), abstract_device=device)
        context = jax.sharding.use_abstract_mesh(mesh)
        options["interpret"] = pltpu.InterpretParams()
    with context:
        out, h = pl.pallas_call(
            kernel,
            out_shape=(output, output),
            in_specs=(hbm, hbm, weight_spec),
            out_specs=(hbm, hbm),
            **options,
        )(residual.reshape(shape), x.reshape(shape), weight)
    return out.reshape(x.shape), h.reshape(x.shape)


def run(residual, x, weight):
    if x.shape == (8192, 4096):
        return _prefill(residual, x, weight)

    # The smaller workloads fit in VMEM with the standard XLA fusions.
    h = (residual + x).astype(jnp.bfloat16)
    hf = h.astype(jnp.float32)
    inv = jax.lax.rsqrt(jnp.mean(hf * hf, axis=-1, keepdims=True) + 1e-5)
    return weight * (hf * inv).astype(jnp.bfloat16), h

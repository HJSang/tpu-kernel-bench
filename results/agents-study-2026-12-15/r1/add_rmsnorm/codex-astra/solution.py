"""Fused bf16 residual update and Llama RMSNorm for one TPU TensorCore."""

import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _prefill(residual, x, weight, block_rows=128, tile_rows=64):
    rows, hidden = residual.shape
    # Four stages for each of two inputs and two outputs. Each transfer
    # covers contiguous, complete rows, so no inter-block reduction is needed.
    block = pl.BlockSpec(
        (block_rows, hidden), lambda i: (i, 0), pipeline_mode=pl.Buffered(4)
    )

    def kernel(r_hbm, x_hbm, w, out_hbm, h_hbm):
        def process(r, delta, out, updated):
            scale = w[...][None, :]

            def tile(i, _):
                sl = pl.ds(i * tile_rows, tile_rows)
                h = r[sl, :] + delta[sl, :]
                updated[sl, :] = h
                hf = h.astype(jnp.float32)
                ss = jnp.sum(hf * hf, axis=-1, keepdims=True)
                inv_rms = lax.rsqrt(ss * (1.0 / hidden) + 1e-5)
                norm = (hf * inv_rms).astype(jnp.bfloat16)
                out[sl, :] = norm * scale

            lax.fori_loop(0, block_rows // tile_rows, tile, None)

        pltpu.emit_pipeline(
            process,
            grid=(rows // block_rows,),
            in_specs=(block, block),
            out_specs=(block, block),
        )(r_hbm, x_hbm, out_hbm, h_hbm)

    # Only the weight vector is resident in VMEM across the entire pipeline.
    hbm = pl.BlockSpec(memory_space=pl.ANY)
    shape = jax.ShapeDtypeStruct(residual.shape, residual.dtype)
    on_tpu = jax.default_backend() == "tpu"
    call = pl.pallas_call(
        kernel,
        out_shape=(shape, shape),
        in_specs=(hbm, hbm, pl.BlockSpec()),
        out_specs=(hbm, hbm),
        interpret=False if on_tpu else pltpu.InterpretParams(),
    )
    if on_tpu:
        return call(residual, x, weight)

    # emit_pipeline needs the target generation to infer DMA tiling on CPU.
    device = jax.sharding.AbstractDevice(
        device_kind="TPU7x", num_cores=1, platform="tpu"
    )
    mesh = jax.sharding.AbstractMesh((1,), ("core",), abstract_device=device)
    with jax.sharding.use_abstract_mesh(mesh):
        return call(residual, x, weight)


def run(residual, x, weight):
    if residual.shape == (8192, 4096):
        return _prefill(residual, x, weight)

    # XLA already keeps the updated residual in VMEM for decode.
    h = (residual + x).astype(jnp.bfloat16)
    hf = h.astype(jnp.float32)
    normed = hf * lax.rsqrt(jnp.mean(hf * hf, axis=-1, keepdims=True) + 1e-5)
    return weight * normed.astype(jnp.bfloat16), h

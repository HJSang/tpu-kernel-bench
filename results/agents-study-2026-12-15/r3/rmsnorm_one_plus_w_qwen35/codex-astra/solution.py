"""Qwen3.5 RMSNorm with a single streaming pass for prefill."""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _prefill(x, weight, block_rows=128):
    rows, width = x.shape
    # Expose the 8-row tiles so HBM and VMEM use the same bf16 layout.
    # One group expands to 40 float32 vector registers at width 5120.
    groups = block_rows // 8
    tiled = x.reshape(rows // 8, 8, width)

    def kernel(x_hbm, weight_ref, y_hbm, scale_ref):
        # Broadcast once per call, outside both loops.
        scale = 1.0 + weight_ref[...].astype(jnp.float32)
        scale_ref[...] = jnp.broadcast_to(scale, (8, width))

        def block(x_ref, y_ref):
            @pl.loop(0, groups)
            def normalize(i):
                xf = x_ref[i, :, :].astype(jnp.float32)
                ss = jnp.sum(xf * xf, axis=1, keepdims=True)
                inv = jax.lax.rsqrt(ss * (1.0 / width) + 1e-6)
                y_ref[i, :, :] = ((xf * inv) * scale_ref[...]).astype(jnp.bfloat16)

        # Four slots per direction allow reads and writes to stay in flight
        # while we process the current block. At 128 rows this uses 10 MiB.
        spec = pl.BlockSpec(
            (groups, 8, width),
            lambda i: (i, 0, 0),
            pipeline_mode=pl.Buffered(4),
        )
        pltpu.emit_pipeline(
            block, grid=(rows // block_rows,), in_specs=[spec], out_specs=[spec]
        )(x_hbm, y_hbm)

    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    on_tpu = jax.default_backend() == "tpu"
    call = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct(tiled.shape, tiled.dtype),
        in_specs=[hbm, pl.BlockSpec(memory_space=pltpu.VMEM)],
        out_specs=hbm,
        scratch_shapes=[pltpu.VMEM((8, width), jnp.float32)],
        # Allow multiple independent float32 accumulators in the reduction.
        compiler_params=pltpu.CompilerParams(shape_invariant_numerics=False),
        interpret=False if on_tpu else pltpu.InterpretParams(),
    )
    if on_tpu:
        return call(tiled, weight).reshape(x.shape)

    # emit_pipeline needs the target's tiling even in CPU interpret mode.
    device = jax.sharding.AbstractDevice("TPU7x", num_cores=1, platform="tpu")
    mesh = jax.sharding.AbstractMesh((1,), ("core",), abstract_device=device)
    with jax.sharding.use_abstract_mesh(mesh):
        return call(tiled, weight).reshape(x.shape)


def run(x, weight):
    if x.shape[0] == 8192:
        return _prefill(x, weight)

    # Keep XLA's short-input path for decode and irregular row counts.
    xf = x.astype(jnp.float32)
    normed = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + 1e-6)
    return (normed * (1.0 + weight.astype(jnp.float32))).astype(jnp.bfloat16)

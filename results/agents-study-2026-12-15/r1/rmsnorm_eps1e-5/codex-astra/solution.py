"""RMSNorm with a streaming TPU kernel for Llama prefill."""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _prefill(x, weight, groups_per_block):
    # Preserve the 8-row HBM tiling in VMEM so each DMA is contiguous.
    rows, hidden = x.shape
    groups = x.reshape(-1, 8, hidden)
    block_shape = (groups_per_block, 8, hidden)
    block = pl.BlockSpec(
        block_shape,
        lambda i: (i, 0, 0),
        pipeline_mode=pl.Buffered(4),
    )

    def kernel(x_ref, weight_ref, out_ref):
        w = jnp.broadcast_to(weight_ref[...], block_shape)

        def normalize(src, dst):
            xf = src[...].astype(jnp.float32)
            ss = jnp.sum(xf * xf, axis=-1, keepdims=True)
            scale = jax.lax.rsqrt(ss * (1.0 / hidden) + 1e-5)
            dst[...] = (xf * scale).astype(jnp.bfloat16) * w

        pltpu.emit_pipeline(
            normalize,
            grid=(groups.shape[0] // groups_per_block,),
            in_specs=[block],
            out_specs=[block],
            trace_scopes=False,
        )(x_ref, out_ref)

    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    options = dict(
        in_specs=[hbm, pl.BlockSpec(memory_space=pltpu.VMEM)],
        out_specs=hbm,
        out_shape=jax.ShapeDtypeStruct(groups.shape, groups.dtype),
        # Allow the compiler to reassociate the float32 sum of squares.
        compiler_params=pltpu.CompilerParams(shape_invariant_numerics=False),
    )
    if jax.default_backend() == "tpu":
        result = pl.pallas_call(kernel, **options)(groups, weight)
    else:
        # emit_pipeline needs the TPU's DMA tiling even in interpret mode.
        device = jax.sharding.AbstractDevice(
            device_kind="TPU7x", num_cores=1, platform="tpu"
        )
        mesh = jax.sharding.AbstractMesh((1,), ("x",), abstract_device=device)
        with jax.sharding.use_abstract_mesh(mesh):
            call = pl.pallas_call(kernel, interpret=pltpu.InterpretParams(), **options)
            result = call(groups, weight)
    return result.reshape(rows, hidden)


def run(x, weight):
    if x.shape == (8192, 4096):
        return _prefill(x, weight, groups_per_block=32)

    xf = x.astype(jnp.float32)
    normed = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + 1e-5)
    return weight * normed.astype(jnp.bfloat16)

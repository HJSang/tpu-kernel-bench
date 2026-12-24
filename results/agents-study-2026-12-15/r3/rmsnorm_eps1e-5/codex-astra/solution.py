"""RMSNorm for the 4096-wide Llama hidden state."""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _normalize(x, weight):
    a = x.astype(jnp.float32)
    mean_square = jnp.sum(a * a, axis=1, keepdims=True) * (1.0 / x.shape[1])
    normalized = a * jax.lax.rsqrt(mean_square + 1e-5)
    return normalized.astype(jnp.bfloat16) * weight


def _decode(x, weight, interpret):
    rows, width = x.shape
    block = 32

    def kernel(x_ref, w_ref, out_ref):
        w = w_ref[...].reshape(1, width)
        out_ref[...] = _normalize(x_ref[...], w)

    tile = pl.BlockSpec((block, width), lambda i: (i, 0))
    weights = pl.BlockSpec((width,), lambda i: (0,))
    # Keep both input transfers in the kernel's pipeline. Otherwise XLA
    # can stage each argument separately before entering the kernel.
    x = pltpu.with_memory_space_constraint(x, pltpu.HBM)
    weight = pltpu.with_memory_space_constraint(weight, pltpu.HBM)
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
        grid=(rows // block,),
        in_specs=(tile, weights),
        out_specs=tile,
        interpret=interpret,
    )(x, weight)


def _prefill(x, weight, interpret):
    rows, width = x.shape
    block, group = 128, 64
    tile = pl.BlockSpec(
        (block, width), lambda i: (i, 0), pipeline_mode=pl.Buffered(8)
    )

    def kernel(x_hbm, w_ref, out_hbm):
        w = jnp.broadcast_to(w_ref[...].reshape(1, width), (group, width))

        def body(x_ref, out_ref):
            # Compute in smaller groups than the 1 MiB DMA blocks.
            @pl.loop(0, block // group)
            def process(i):
                s = pl.ds(i * group, group)
                out_ref[s, :] = _normalize(x_ref[s, :], w)

        pltpu.emit_pipeline(
            body,
            grid=(rows // block,),
            in_specs=(tile,),
            out_specs=(tile,),
            trace_scopes=False,
        )(x_hbm, out_hbm)

    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    call = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
        in_specs=(hbm, pl.BlockSpec(memory_space=pltpu.VMEM)),
        out_specs=hbm,
        interpret=interpret,
    )
    if interpret:
        # emit_pipeline needs the target tiling even in the CPU interpreter.
        device = jax.sharding.AbstractDevice(
            device_kind="TPU7x", num_cores=1, platform="tpu"
        )
        mesh = jax.sharding.AbstractMesh((1,), ("core",), abstract_device=device)
        with jax.sharding.use_abstract_mesh(mesh):
            return call(x, weight)
    return call(x, weight)


def run(x, weight):
    if x.shape not in ((64, 4096), (8192, 4096)):
        return _normalize(x, weight)
    interpret = pltpu.InterpretParams() if jax.default_backend() != "tpu" else False
    if x.shape[0] == 64:
        return _decode(x, weight, interpret)
    return _prefill(x, weight, interpret)

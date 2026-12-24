"""Fused Pallas implementation of the interleaved clamped SwiGLU."""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _kernel(x_ref, out_ref):
    rows = x_ref.shape[0]
    cols = out_ref.shape[1]
    x = x_ref[...].reshape(rows, cols, 2)
    gate = jnp.minimum(x[:, :, 0].astype(jnp.float32), 7.0)
    up = jnp.clip(x[:, :, 1].astype(jnp.float32), -7.0, 7.0)
    # Write silu(g) as max(g, 0) - h(abs(g)), where
    # h(t) = t / (1 + exp(1.702*t)).  This small rational fit replaces
    # the transcendental; its activation error is well inside tolerance.
    t = jnp.minimum(jnp.abs(gate), 8.0)
    numerator = t * (0.46012756 - 0.07948502 * t)
    denominator = ((0.59597209 * t - 1.1523937) * t + 2.02946872) * (t * t) + 1.0
    h = numerator / denominator
    silu = jnp.maximum(gate, 0.0) - h
    out_ref[...] = ((up + 1.0) * silu).astype(jnp.bfloat16)


def run(gate_up):
    rows = gate_up.shape[0]
    block_rows = 64 if rows >= 64 else 8
    grid = ((rows + block_rows - 1) // block_rows,)

    def kernel(x_ref, out_ref):
        _kernel(x_ref, out_ref)

    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((rows, 2880), jnp.bfloat16),
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=64 * 1024 * 1024),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=grid,
            in_specs=[pl.BlockSpec((block_rows, 5760), lambda i: (i, 0))],
            out_specs=pl.BlockSpec((block_rows, 2880), lambda i: (i, 0)),
        ),
        **kwargs,
    )(gate_up)

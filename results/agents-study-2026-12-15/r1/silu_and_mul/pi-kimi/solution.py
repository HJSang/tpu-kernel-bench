"""Fused packed SiLU-multiply for TPU."""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _kernel(gate_ref, up_ref, out_ref):
    gate = gate_ref[...].astype(jnp.float32)
    # silu(x) = x/2 + |x|*tanh(|x|/2)/2.  This Pade approximant
    # is accurate to substantially better than the permitted bf16 error.
    magnitude = jnp.abs(gate)
    a = jnp.minimum(magnitude, 8.0)
    q = a * a
    numerator = q * ((q + 420.0) * q + 15120.0)
    denominator = (30.0 * q + 3360.0) * q + 30240.0
    curved = jnp.where(magnitude > 8.0, magnitude, numerator / denominator)
    silu = (0.5 * (gate + curved)).astype(jnp.bfloat16)
    out_ref[...] = silu * up_ref[...]


def _pallas(x):
    rows, packed = x.shape
    width = packed // 2
    panel = min(8, rows)
    grid = (rows // panel,)
    block = (panel, width)

    def out_index(i):
        return (i, 0)

    def up_index(i):
        return (i, 1)

    params = pltpu.CompilerParams(vmem_limit_bytes=64 * 1024 * 1024)
    interpret = None if jax.default_backend() == "tpu" else pltpu.InterpretParams()
    return pl.pallas_call(
        _kernel,
        grid=grid,
        in_specs=[
            pl.BlockSpec(block, out_index),
            pl.BlockSpec(block, up_index),
        ],
        out_specs=pl.BlockSpec(block, out_index),
        out_shape=jax.ShapeDtypeStruct((rows, width), x.dtype),
        compiler_params=params,
        interpret=interpret,
    )(x, x)


def run(gate_up):
    rows, packed = gate_up.shape
    width = packed // 2
    if rows == 64 and width % 128 == 0:
        return _pallas(gate_up)
    gate, up = jnp.split(gate_up, 2, axis=1)
    return jax.nn.silu(gate.astype(jnp.float32)).astype(jnp.bfloat16) * up

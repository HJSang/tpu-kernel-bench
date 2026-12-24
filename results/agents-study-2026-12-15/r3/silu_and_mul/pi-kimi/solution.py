"""Packed SiLU-multiply, with a single-tile Pallas kernel for decode."""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _decode_kernel(gate_ref, up_ref, out_ref):
    gate = gate_ref[...].astype(jnp.float32)
    activated = jax.nn.silu(gate).astype(jnp.bfloat16)
    out_ref[...] = activated * up_ref[...]


def _decode(gate_up):
    block = (64, 9728)
    interpret = pltpu.InterpretParams() if jax.default_backend() != "tpu" else None
    return pl.pallas_call(
        _decode_kernel,
        out_shape=jax.ShapeDtypeStruct(block, jnp.bfloat16),
        grid=(1,),
        in_specs=(
            pl.BlockSpec(block, lambda _: (0, 0)),
            pl.BlockSpec(block, lambda _: (0, 1)),
        ),
        out_specs=pl.BlockSpec(block, lambda _: (0, 0)),
        interpret=interpret,
    )(gate_up, gate_up)


def run(gate_up):
    if gate_up.shape == (64, 19456):
        return _decode(gate_up)
    gate, up = jnp.split(gate_up, 2, axis=1)
    return jax.nn.silu(gate.astype(jnp.float32)).astype(jnp.bfloat16) * up

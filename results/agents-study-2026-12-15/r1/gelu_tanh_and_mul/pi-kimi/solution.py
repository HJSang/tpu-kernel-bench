"""Fused gate-first tanh GELU and up product."""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_INTERMEDIATE = 21504
_C = 0.7978845608028654


def _kernel(gate_ref, up_ref, out_ref):
    gate = gate_ref[...].astype(jnp.float32)
    up = up_ref[...]
    inner = _C * (gate + 0.044715 * gate * gate * gate)
    activated = (0.5 * gate * (1.0 + jnp.tanh(inner))).astype(jnp.bfloat16)
    out_ref[...] = activated * up


def _pallas(gate_up):
    tokens = gate_up.shape[0]
    block_tokens = 64
    block_cols = 1024
    column_blocks = _INTERMEDIATE // block_cols
    gate_spec = pl.BlockSpec((block_tokens, block_cols), lambda i, j: (i, j))
    up_spec = pl.BlockSpec((block_tokens, block_cols),
                           lambda i, j: (i, j + column_blocks))
    out_spec = pl.BlockSpec((block_tokens, block_cols), lambda i, j: (i, j))
    return pl.pallas_call(
        _kernel,
        out_shape=jax.ShapeDtypeStruct((tokens, _INTERMEDIATE), jnp.bfloat16),
        grid=(tokens // block_tokens, column_blocks),
        in_specs=(gate_spec, up_spec),
        out_specs=out_spec,
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else None,
    )(gate_up, gate_up)


def run(gate_up):
    if gate_up.shape[0] == 64:
        return _pallas(gate_up)
    gate, up = jnp.split(gate_up, 2, axis=-1)
    return jax.nn.gelu(gate.astype(jnp.float32), approximate=True).astype(jnp.bfloat16) * up

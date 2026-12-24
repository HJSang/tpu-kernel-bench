import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


_N = 21504


def _kernel(gate_ref, up_ref, out_ref):
    gate = gate_ref[...].astype(jnp.float32)
    x3 = gate * gate * gate
    z = 0.7978845608028654 * (gate + 0.044715 * x3)
    activated = 0.5 * gate * (1.0 + jnp.tanh(z))
    out_ref[...] = activated.astype(jnp.bfloat16) * up_ref[...]


def _fused(gate_up, token_block, col_block):
    tokens = gate_up.shape[0]
    grid = (tokens // token_block, _N // col_block)
    up_col = _N // col_block

    def gate_index(i, j):
        return i, j

    def up_index(i, j):
        return i, j + up_col

    return pl.pallas_call(
        _kernel,
        out_shape=jax.ShapeDtypeStruct((tokens, _N), gate_up.dtype),
        grid=grid,
        in_specs=[
            pl.BlockSpec((token_block, col_block), gate_index),
            pl.BlockSpec((token_block, col_block), up_index),
        ],
        out_specs=pl.BlockSpec((token_block, col_block), gate_index),
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=64 * 1024 * 1024),
        interpret=None if jax.default_backend() == "tpu" else pltpu.InterpretParams(),
    )(gate_up, gate_up)


def _baseline(gate_up):
    gate, up = jnp.split(gate_up, 2, axis=-1)
    return jax.nn.gelu(gate.astype(jnp.float32), approximate=True).astype(jnp.bfloat16) * up


def run(gate_up):
    if gate_up.shape != (64, 2 * _N):
        return _baseline(gate_up)
    return _fused(gate_up, 8, 21504)

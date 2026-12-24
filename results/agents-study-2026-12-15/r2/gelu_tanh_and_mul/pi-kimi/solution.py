"""Fused gate-first GELU-tanh and multiply."""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_INTERMEDIATE = 21504
_BLOCK_COLS = 21504


def _gelu_mul_kernel(gate_ref, up_ref, out_ref):
    gate = gate_ref[...].astype(jnp.float32)
    up = up_ref[...]
    c = 0.7978845608028654
    inner = c * (gate + 0.044715 * gate * gate * gate)
    # Minimax [3/2] rational approximation to tanh on the saturated interval.
    z = jnp.clip(inner, -3.0800183632402156, 3.0800183632402156)
    z2 = z * z
    t = z * (1.0 + 0.050311836441486915 * z2) / (1.0 + 0.37422195958339993 * z2)
    activated = (0.5 * gate * (1.0 + t)).astype(jnp.bfloat16)
    out_ref[...] = activated * up


def _decode(gate_up):
    tokens = gate_up.shape[0]
    block = (8, _BLOCK_COLS)
    tiles = _INTERMEDIATE // _BLOCK_COLS
    return pl.pallas_call(
        _gelu_mul_kernel,
        out_shape=jax.ShapeDtypeStruct((tokens, _INTERMEDIATE), gate_up.dtype),
        grid=(tokens // 8, tiles),
        in_specs=[
            pl.BlockSpec(block, lambda i, j: (i, j)),
            pl.BlockSpec(block, lambda i, j: (i, j + tiles)),
        ],
        out_specs=pl.BlockSpec(block, lambda i, j: (i, j)),
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else None,
    )(gate_up, gate_up)


def run(gate_up):
    if gate_up.shape == (64, 2 * _INTERMEDIATE):
        return _decode(gate_up)
    gate, up = jnp.split(gate_up, 2, axis=-1)
    return jax.nn.gelu(gate.astype(jnp.float32), approximate=True).astype(jnp.bfloat16) * up

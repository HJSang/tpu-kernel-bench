import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

F32 = jnp.float32
BF16 = jnp.bfloat16


def _kernel(x_ref, state_ref, weight_ref, out_ref, new_state_ref):
    tokens = x_ref.shape[1]
    raw = jnp.concatenate([state_ref[0].astype(BF16), x_ref[0]], axis=0)
    weight = weight_ref[...].astype(F32)
    acc = raw[:tokens].astype(F32) * weight[None, :, 0]
    for r in range(1, 4):
        acc += raw[r:r + tokens].astype(F32) * weight[None, :, r]
    activated = jax.nn.silu(acc.astype(BF16).astype(F32)).astype(BF16)
    out_ref[0] = activated
    new_state_ref[0] = raw[-3:].astype(F32)


def run(x, conv_state, weight):
    channels = x.shape[2]
    block_channels = 128
    grid = (x.shape[0], channels // block_channels)
    token_block = (1, x.shape[1], block_channels)
    state_block = (1, 3, block_channels)

    def x_index(b, c):
        return b, 0, c

    def weight_index(b, c):
        return c, 0

    specs = [
        pl.BlockSpec(token_block, x_index),
        pl.BlockSpec(state_block, x_index),
        pl.BlockSpec((block_channels, 4), weight_index),
    ]
    out_specs = [pl.BlockSpec(token_block, x_index), pl.BlockSpec(state_block, x_index)]
    shapes = [jax.ShapeDtypeStruct(x.shape, BF16), jax.ShapeDtypeStruct(conv_state.shape, F32)]
    interpret = pltpu.InterpretParams() if jax.default_backend() != "tpu" else None
    return pl.pallas_call(
        _kernel,
        grid=grid,
        in_specs=specs,
        out_specs=out_specs,
        out_shape=shapes,
        interpret=interpret,
    )(x, conv_state, weight)

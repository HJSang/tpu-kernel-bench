import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

F32 = jnp.float32
BF16 = jnp.bfloat16


def _kernel(x_ref, h_ref, state_ref, w_ref, out_ref, tokens_per_block):
    t = pl.program_id(1)
    x = x_ref[0]
    history = h_ref[0]
    first_history = jnp.concatenate(
        [x[:5], state_ref[0].astype(BF16)], axis=0)
    history = jnp.where(t == 0, first_history, history)
    raw = jnp.concatenate([history, x], axis=0)

    w = w_ref[...].astype(F32)
    n = tokens_per_block
    acc = raw[5:5 + n].astype(F32) * w[None, :, 0]
    acc += raw[6:6 + n].astype(F32) * w[None, :, 1]
    acc += raw[7:7 + n].astype(F32) * w[None, :, 2]
    acc += raw[8:8 + n].astype(F32) * w[None, :, 3]
    v = acc.astype(BF16).astype(F32)
    out_ref[0] = (v * jax.nn.sigmoid(v)).astype(BF16)


def _reference_path(x, conv_state, weight):
    tokens = x.shape[1]
    raw = jnp.concatenate([conv_state.astype(BF16), x], axis=1)
    wf = weight.astype(F32)
    acc = raw[:, 0:tokens].astype(F32) * wf[None, :, 0]
    for r in range(1, 4):
        acc += raw[:, r:r + tokens].astype(F32) * wf[None, :, r]
    v = acc.astype(BF16).astype(F32)
    return (v * jax.nn.sigmoid(v)).astype(BF16), raw[:, -3:].astype(F32)


def run(x, conv_state, weight):
    batch, tokens, channels = x.shape
    if tokens < 8:
        return _reference_path(x, conv_state, weight)

    nt = 512
    nc = 1024
    token_blocks = tokens // nt
    channel_blocks = channels // nc

    def x_index(b, t, c):
        return b, t, c

    def h_index(b, t, c):
        return b, jnp.maximum(t * (nt // 8) - 1, 0), c

    def state_index(b, t, c):
        return b, 0, c

    def w_index(b, t, c):
        return c, 0

    specs = [
        pl.BlockSpec((1, nt, nc), x_index),
        pl.BlockSpec((1, 8, nc), h_index),
        pl.BlockSpec((1, 3, nc), state_index),
        pl.BlockSpec((nc, 4), w_index),
    ]
    out_spec = pl.BlockSpec((1, nt, nc), x_index)
    output_type = jax.ShapeDtypeStruct(x.shape, BF16)
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    out = pl.pallas_call(
        lambda *refs: _kernel(*refs, nt),
        grid=(batch, token_blocks, channel_blocks),
        in_specs=specs,
        out_specs=out_spec,
        out_shape=output_type,
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=32 * 1024 * 1024),
        name="causal_conv1d_silu",
        **kwargs,
    )(x, x, conv_state, weight)
    return out, x[:, -3:, :].astype(F32)

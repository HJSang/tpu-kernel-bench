"""Fused depthwise causal convolution and SiLU for TPU."""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

BF16 = jnp.bfloat16
F32 = jnp.float32


def _reference_small(x, conv_state, weight):
    tokens = x.shape[1]
    raw = jnp.concatenate([conv_state.astype(BF16), x], axis=1)
    wf = weight.astype(F32)
    acc = raw[:, 0:tokens].astype(F32) * wf[None, :, 0]
    for r in range(1, 4):
        acc += raw[:, r:r + tokens].astype(F32) * wf[None, :, r]
    out = jax.nn.silu(acc.astype(BF16).astype(F32)).astype(BF16)
    return out, raw[:, -3:].astype(F32)


def _make_kernel(time_block):
    def kernel(x_ref, state_ref, weight_ref, out_ref):
        tile = pl.program_id(1)
        # Eight extra rows keep the block row count a multiple of eight.
        # Except in the first tile, rows 5:8 are the three history values.
        history = jnp.where(tile == 0, state_ref[0].astype(BF16),
                            x_ref[0, 5:8, :])
        current_start = jnp.where(tile == 0, 0, 8)
        current = x_ref[0, pl.ds(current_start, time_block), :]
        raw = jnp.concatenate([history, current], axis=0)
        acc = raw[0:time_block, :].astype(F32) * weight_ref[:, 0][None, :].astype(F32)
        for r in range(1, 4):
            acc += raw[r:r + time_block, :].astype(F32) * weight_ref[:, r][None, :].astype(F32)
        out_ref[0] = jax.nn.silu(acc.astype(BF16).astype(F32)).astype(BF16)

    return kernel


def _run_tpu(x, conv_state, weight, time_block=128, channel_block=10240):
    batch, tokens, channels = x.shape

    def x_index(b, t, c):
        return b, jnp.maximum(t * time_block - 8, 0), c * channel_block

    def state_index(b, t, c):
        return b, 0, c * channel_block

    def out_index(b, t, c):
        return b, t * time_block, c * channel_block

    kernel = _make_kernel(time_block)
    call = lambda **kwargs: pl.pallas_call(
        kernel,
        grid=(batch, tokens // time_block, channels // channel_block),
        in_specs=[
            pl.BlockSpec((pl.Element(1), pl.Element(time_block + 8), pl.Element(channel_block)), x_index),
            pl.BlockSpec((pl.Element(1), pl.Element(3), pl.Element(channel_block)), state_index),
            pl.BlockSpec((pl.Element(channel_block), pl.Element(4)), lambda b, t, c: (c * channel_block, 0)),
        ],
        out_specs=pl.BlockSpec((pl.Element(1), pl.Element(time_block), pl.Element(channel_block)), out_index),
        out_shape=jax.ShapeDtypeStruct(x.shape, BF16),
        **kwargs,
    )(x, conv_state, weight)

    if jax.default_backend() == "tpu":
        out = call(compiler_params=pltpu.CompilerParams(vmem_limit_bytes=64 * 1024 * 1024))
    else:
        out = call(interpret=pltpu.InterpretParams())
    return out, x[:, -3:, :].astype(F32)


def run(x, conv_state, weight):
    if x.shape[1] < 8:
        return _reference_small(x, conv_state, weight)
    return _run_tpu(x, conv_state, weight)

"""Width-four causal depthwise convolution with bf16 rounding before and after SiLU."""

import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


_F32 = jnp.float32
_BF16 = jnp.bfloat16
_BT = 1024
_BC = 2560


def _silu(acc):
    z = acc.astype(_BF16).astype(_F32)
    return z * lax.logistic(z)


def _paired_conv(raw, w0, w1, w2, w3, interpret):
    # Each word holds two successive tokens in one channel. The bf16
    # bits are the high 16 bits of the corresponding float32 value.
    words = pltpu.bitcast(raw, jnp.uint32)
    even = lax.bitcast_convert_type(words << jnp.uint32(16), _F32)
    odd = lax.bitcast_convert_type(words & jnp.uint32(0xffff0000), _F32)

    # For t even, a through e are x[t-3] through x[t+1]. Discard the
    # leading 8 pairs after shifting so no wrapped values contribute.
    a = pltpu.roll(odd, 2, axis=0)[8:]
    b = pltpu.roll(even, 1, axis=0)[8:]
    c = pltpu.roll(odd, 1, axis=0)[8:]
    d = even[8:]
    e = odd[8:]
    y0 = _silu(a * w0 + b * w1 + c * w2 + d * w3)
    y1 = _silu(b * w0 + c * w1 + d * w2 + e * w3)

    if interpret:
        # pack_elementwise has no CPU lowering.
        return jnp.stack((y0, y1), axis=1).reshape(-1, 128).astype(_BF16)
    packed = pltpu.pack_elementwise((y0, y1), packed_dtype=_BF16)
    return pltpu.bitcast(packed, _BF16)


def _stream(x, conv_state, weight):
    batch, tokens, channels = x.shape
    interpret = jax.default_backend() != "tpu"

    def kernel(x_ref, state_ref, w_ref, out_ref, history):
        @pl.when(pl.program_id(2) == 0)
        def init():
            history[...] = state_ref[...]

        @pl.loop(0, _BC // 128)
        def columns(i):
            col = pl.ds(i * 128, 128)
            x_tile = x_ref[:, col]
            raw = jnp.concatenate((history[:, col], x_tile), axis=0)
            history[:, col] = x_tile[-16:]
            w = [w_ref[r:r + 1, col] for r in range(4)]
            out_ref[:, col] = _paired_conv(raw, *w, interpret)

    # Only the short history is padded. Keep one whole vector of it per
    # channel group in scratch across successive time blocks.
    state = jnp.pad(conv_state.astype(_BF16), ((0, 0), (13, 0), (0, 0)))
    x_spec = pl.BlockSpec((None, _BT, _BC), lambda b, c, t: (b, t, c))
    state_spec = pl.BlockSpec((None, 16, _BC), lambda b, c, t: (b, 0, c))
    w_spec = pl.BlockSpec((4, _BC), lambda b, c, t: (0, c))
    out = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
        grid=(batch, channels // _BC, tokens // _BT),
        in_specs=(x_spec, state_spec, w_spec),
        out_specs=x_spec,
        scratch_shapes=(pltpu.VMEM((16, _BC), _BF16),),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=(pltpu.PARALLEL, pltpu.PARALLEL, pltpu.ARBITRARY)
        ),
        interpret=pltpu.InterpretParams() if interpret else False,
    )(x, state, weight.T.astype(_F32))
    return out, x[:, -3:].astype(_F32)


def run(x, conv_state, weight):
    _, tokens, channels = x.shape
    if tokens >= _BT and tokens % _BT == 0 and channels % _BC == 0:
        return _stream(x, conv_state, weight)

    # A short prefill can leave part of the old state in the returned cache.
    raw = jnp.concatenate((conv_state.astype(_BF16), x), axis=1)
    w = weight.astype(_F32)
    acc = raw[:, :tokens].astype(_F32) * w[:, 0]
    for r in range(1, 4):
        acc += raw[:, r:r + tokens].astype(_F32) * w[:, r]
    return _silu(acc).astype(_BF16), raw[:, -3:].astype(_F32)

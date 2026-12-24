"""Fused causal width-four depthwise convolution and SiLU."""
import math

import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


BF16 = jnp.bfloat16
F32 = jnp.float32
STEP = 128
LANES = 128


def _unpack(pairs, i):
    if jax.default_backend() != "tpu":
        # The CPU interpreter has no unpack_elementwise primitive.
        return pltpu.bitcast(pairs, BF16)[i::2].astype(F32)
    return pltpu.unpack_elementwise(
        pairs, index=i, packed_dtype=BF16, unpacked_dtype=F32
    )


def _pack(even, odd):
    if jax.default_backend() != "tpu":
        return jnp.stack([even, odd], axis=1).reshape(STEP, LANES).astype(BF16)
    bits = pltpu.pack_elementwise((even, odd), packed_dtype=BF16)
    return pltpu.bitcast(bits, BF16)


def _activate(x):
    # Round once to bf16 precision, leaving the value in f32 for SiLU.
    x = lax.reduce_precision(x, exponent_bits=8, mantissa_bits=7)
    return x * lax.logistic(x)


def _kernel(x_ref, history_ref, w_ref, out_ref, carry_ref=None):
    tokens, width = x_ref.shape

    # Only long sequences need a carry between successive grid points.
    if carry_ref is not None:
        @pl.when(pl.program_id(2) == 0)
        def init():
            carry_ref[...] = pltpu.bitcast(history_ref[...], jnp.uint32)

    def channels(j, _):
        c = pl.ds(j * LANES, LANES)
        w0, w1, w2, w3 = (w_ref[k, :, c] for k in range(4))
        if carry_ref is None:
            history = pltpu.bitcast(history_ref[:, c], jnp.uint32)
        else:
            history = carry_ref[:, c]

        def stream(i, prev):
            t = pl.ds(i * STEP, STEP)
            # One word per (even, odd) pair. Shift whole pairs across
            # sublanes, sharing the shifted inputs between the two outputs.
            pairs = pltpu.bitcast(x_ref[t, c], jnp.uint32)
            window = jnp.concatenate((prev, pairs), axis=0)
            prior = window[7:-1, :]
            xm3 = _unpack(window[6:-2, :], 1)
            xm2, xm1 = _unpack(prior, 0), _unpack(prior, 1)
            x0, x1 = _unpack(pairs, 0), _unpack(pairs, 1)
            even = xm3 * w0 + xm2 * w1 + xm1 * w2 + x0 * w3
            odd = xm2 * w0 + xm1 * w1 + x0 * w2 + x1 * w3
            out_ref[t, c] = _pack(_activate(even), _activate(odd))
            return pairs[-8:, :]

        last = lax.fori_loop(0, tokens // STEP, stream, history)
        if carry_ref is not None:
            carry_ref[:, c] = last

    lax.fori_loop(0, width // LANES, channels, None)


def _jax_conv(x, conv_state, weight):
    raw = jnp.concatenate((conv_state.astype(BF16), x), axis=1)
    w = weight.astype(F32)
    taps = [raw[:, k:k + x.shape[1]].astype(F32) * w[:, k] for k in range(4)]
    y = sum(taps).astype(BF16).astype(F32)
    return jax.nn.silu(y).astype(BF16), raw[:, -3:].astype(F32)


def run(x, conv_state, weight):
    batch, tokens, channels = x.shape
    if tokens < STEP or tokens % STEP or channels % LANES:
        return _jax_conv(x, conv_state, weight)

    # At most 4 MiB per x or y block. Stream time in order for each
    # independent (batch, channel block), keeping taps local across time.
    height = math.gcd(tokens, 2048)
    width = math.gcd(channels, 1024)
    steps = tokens // height
    tile = pl.BlockSpec((None, height, width), lambda b, j, t: (b, t, j))
    hist = pl.BlockSpec((None, 16, width), lambda b, j, t: (b, 0, j))
    taps = pl.BlockSpec((4, 1, width), lambda b, j, t: (0, 0, j))
    scratch = [pltpu.VMEM((8, width), jnp.uint32)] if steps > 1 else []
    # Right-align the three history tokens in one packed vector tile.
    history = jnp.pad(conv_state.astype(BF16), ((0, 0), (13, 0), (0, 0)))
    weights = weight.T.astype(F32)[:, None, :]
    y = pl.pallas_call(
        _kernel,
        out_shape=jax.ShapeDtypeStruct(x.shape, BF16),
        grid=(batch, channels // width, steps),
        in_specs=[tile, hist, taps],
        out_specs=tile,
        scratch_shapes=scratch,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "arbitrary")
        ),
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else False,
    )(x, history, weights)
    return y, x[:, -3:].astype(F32)

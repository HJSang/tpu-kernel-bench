"""Width-four causal depthwise convolution with a bf16 SiLU input."""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


BF16 = jnp.bfloat16
F32 = jnp.float32


def _short(x, conv_state, weight):
    raw = jnp.concatenate((conv_state.astype(BF16), x), axis=1)
    n = x.shape[1]
    w = weight.astype(F32)
    acc = raw[:, :n].astype(F32) * w[:, 0]
    for k in range(1, 4):
        acc += raw[:, k:k + n].astype(F32) * w[:, k]
    y = jax.nn.silu(acc.astype(BF16).astype(F32))
    return y.astype(BF16), raw[:, -3:].astype(F32)


def _prefill(x, conv_state, weight, block_t, block_c):
    batch, tokens, channels = x.shape
    interpret = jax.default_backend() != "tpu"

    # Each TPU word holds two adjacent tokens at the same channel.
    # The CPU interpreter needs bitcast equivalents for these two primitives.
    def unpack(words, index):
        if interpret:
            return jax.lax.bitcast_convert_type(words, BF16)[..., index].astype(F32)
        return pltpu.unpack_elementwise(
            words, index=index, packed_dtype=BF16, unpacked_dtype=F32
        )

    def pack(even, odd):
        if interpret:
            pairs = jnp.stack((even, odd), axis=-1).astype(BF16)
            return jax.lax.bitcast_convert_type(pairs, jnp.uint32)
        return pltpu.pack_elementwise((even, odd), packed_dtype=BF16)

    def kernel(x_ref, history_ref, w_ref, y_ref, carry):
        @pl.when(pl.program_id(2) == 0)
        def init():
            carry[...] = history_ref[...]

        def body(i, _):
            col = pl.ds(i * 128, 128)
            w0, w1, w2, w3 = (w_ref[k:k + 1, col] for k in range(4))
            xs = x_ref[:, col]
            # One complete vector of pairs precedes the block. Only its
            # last three tokens contribute, and no wrapped rows survive.
            seq = jnp.concatenate((carry[:, col], xs), axis=0)
            carry[:, col] = xs[-16:]
            words = pltpu.bitcast(seq, jnp.uint32)
            e, o = unpack(words, 0), unpack(words, 1)
            e0, o0 = e[8:], o[8:]
            e1 = pltpu.roll(e, 1, axis=0)[8:]
            o1 = pltpu.roll(o, 1, axis=0)[8:]
            o2 = pltpu.roll(o, 2, axis=0)[8:]

            # For pair i, the odd output advances the window by one token.
            even = o2 * w0 + e1 * w1 + o1 * w2 + e0 * w3
            odd = e1 * w0 + o1 * w1 + e0 * w2 + o0 * w3
            conv = pack(even, odd)  # round to bf16 before SiLU
            out = pack(jax.nn.silu(unpack(conv, 0)), jax.nn.silu(unpack(conv, 1)))
            y_ref[:, col] = pltpu.bitcast(out, BF16)

        jax.lax.fori_loop(0, block_c // 128, body, None)

    tile = pl.BlockSpec((None, block_t, block_c), lambda b, c, t: (b, t, c))
    history = jnp.pad(conv_state.astype(BF16), ((0, 0), (13, 0), (0, 0)))
    y = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
        grid=(batch, channels // block_c, tokens // block_t),
        in_specs=[
            tile,
            pl.BlockSpec((None, 16, block_c), lambda b, c, t: (b, 0, c)),
            pl.BlockSpec((4, block_c), lambda b, c, t: (0, c)),
        ],
        out_specs=tile,
        scratch_shapes=(pltpu.VMEM((16, block_c), BF16),),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "arbitrary")
        ),
        interpret=pltpu.InterpretParams() if interpret else False,
    )(x, history, weight.T.astype(F32))
    return y, x[:, -3:].astype(F32)


def run(x, conv_state, weight):
    # Double-buffered x and y tiles occupy 20 MiB in total.
    block_t, block_c = 2048, 1280
    if x.shape[1] % block_t or x.shape[2] % block_c:
        return _short(x, conv_state, weight)
    return _prefill(x, conv_state, weight, block_t, block_c)

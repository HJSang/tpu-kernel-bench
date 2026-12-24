"""MXFP4 linear (gpt-oss expert weights).

`out = bf16(bf16(x @ W^T) + bias)`, with W stored as MXFP4 (two e2m1 codes per byte, one
2^(s-127) scale per group of 32 inputs), dequantized the way Hugging Face does.

Two paths, chosen from the shapes:
  * few tokens (decode): one fused Pallas kernel per block of output channels.  It streams the packed
    nibbles + scales from HBM, unpacks and scales them in VMEM and runs the bf16 MXU matmul on the
    tile it just built, so the dequantized weights never reach HBM.  Each packed byte carries two
    inputs, so the kernel reads half the bytes a bf16 weight tile would need.
  * many tokens (prefill): the plain JAX path (dequantize to bf16, one big matmul), where XLA's
    tiling is already good and the dequantization cost is amortized over many rows.

Note on the k layout: the low nibble of a byte is input 32g+2i, the high one 32g+2i+1, so the two
nibble streams are the even/odd inputs of each group.  The dot product is order-free in k, so the
kernel contracts each stream separately against the matching (even/odd) strided slice of x: that
costs a shuffle on the small x tile instead of on the (much larger) weight tile.
"""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

FP4_VALUES = jnp.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], jnp.float32)

def _plain(x, w_blocks, w_scales, bias):
    n, groups, _ = w_blocks.shape
    lo, hi = FP4_VALUES[w_blocks & 0x0F], FP4_VALUES[w_blocks >> 4]
    vals = jnp.stack([lo, hi], axis=-1).reshape(n, groups, 32)
    w = (vals * jnp.exp2(w_scales.astype(jnp.float32) - 127.0)[..., None]).reshape(n, -1)
    w = w.astype(jnp.bfloat16)
    y = jnp.dot(x, w.T, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
    return y + bias


def _values(code, sbase):
    """[rows, groups, 16] e2m1 codes (0..15) -> bf16 values.

    For the six normal codes the bf16 bit pattern is affine in the code: the code is
    `2*exponent+mantissa`, and `(exponent << 7) + (mantissa << 6) == (code << 6)`, so the value
    `2^(exponent-1) * (1 + mantissa/2) * 2^(scale-128)` is `0x3F00 + (code << 6) + (scale-127)<<7`,
    i.e. exactly `sbase + (code << 6)` (mantissa field at bit 6, exponent field at bit 7).  The two
    subnormal codes (0, 1) need fixing up: code 1 is `sbase` itself and code 0 is zero.
    """
    mag = code & 7
    sign = jnp.left_shift(code, 12) & 0x8000            # bf16 sign bit
    bits = sbase + jnp.left_shift(mag, 6) * (mag > 1) + sign
    bits = jnp.where(mag == 0, sign, bits)
    return jax.lax.bitcast_convert_type(bits.astype(jnp.uint16), jnp.bfloat16)


def _kernel(rows, groups, tokens):
    half = groups * 16
    k = 2 * half

    def body(wb_ref, ws_ref, x_ref, b_ref, o_ref):
        wb = wb_ref[...]                                            # [rows, groups, 16] uint8
        sbase = jnp.left_shift(ws_ref[...].astype(jnp.int32) - 127, 7) + 0x3F00
        sbase = sbase[:, :, None]
        lo = (wb & 0x0F).astype(jnp.int32)
        hi = jnp.right_shift(wb, 4).astype(jnp.int32)
        ve = jnp.reshape(_values(lo, sbase), (rows, half))
        vo = jnp.reshape(_values(hi, sbase), (rows, half))
        x = x_ref[0:tokens, 0:k]                                    # [tokens, k] bf16
        x3 = jnp.reshape(x, (tokens, groups, 16, 2))
        xe = jnp.reshape(x3[:, :, :, 0], (tokens, half))             # inputs 32g+2i
        xo = jnp.reshape(x3[:, :, :, 1], (tokens, half))             # inputs 32g+2i+1
        acc = jax.lax.dot_general(xe, ve, (((1,), (1,)), ((), ())),
                                  preferred_element_type=jnp.float32)
        acc = acc + jax.lax.dot_general(xo, vo, (((1,), (1,)), ((), ())),
                                        preferred_element_type=jnp.float32)
        o_ref[...] = (acc + jnp.reshape(b_ref[...], (rows,))[None, :]).astype(jnp.bfloat16)

    return body


def _decode(x, w_blocks, w_scales, bias, rows):
    n, groups, _ = w_blocks.shape
    tokens, k = x.shape
    body = _kernel(rows, groups, tokens)
    return pl.pallas_call(
        body,
        out_shape=jax.ShapeDtypeStruct((tokens, n), jnp.bfloat16),
        grid=(n // rows,),
        in_specs=[
            pl.BlockSpec((rows, groups, 16), lambda i: (i, 0, 0)),
            pl.BlockSpec((rows, groups), lambda i: (i, 0)),
            pl.BlockSpec((tokens, k), lambda i: (0, 0)),
            # rank 1 blocks of 576 are not allowed, so the bias arrives as [n/8, 8]
            pl.BlockSpec((rows // 8, 8), lambda i: (i, 0)),
        ],
        out_specs=pl.BlockSpec((tokens, rows), lambda i: (0, i)),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else False,
    )(w_blocks, w_scales, x, jnp.reshape(bias, (n // 8, 8)))


ROWS = (384, 512, 640, 768, 896, 1024, 1152, 256, 128)


def run(x, w_blocks, w_scales, bias):
    n, groups, _ = w_blocks.shape
    tokens, k = x.shape
    rows = next((r for r in ROWS if n % r == 0 and n // r >= 2), 0)
    if rows and tokens <= 128 and tokens % 8 == 0 and k == 32 * groups:
        return _decode(x, w_blocks, w_scales, bias, rows)
    return _plain(x, w_blocks, w_scales, bias)

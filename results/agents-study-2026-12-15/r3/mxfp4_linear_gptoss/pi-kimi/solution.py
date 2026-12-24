import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


_FP4_VALUES = jnp.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                         -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], jnp.float32)


def _reference_path(x, w_blocks, w_scales, bias):
    n, groups, _ = w_blocks.shape
    lo = _FP4_VALUES[w_blocks & 0x0f]
    hi = _FP4_VALUES[w_blocks >> 4]
    vals = jnp.stack([lo, hi], axis=-1).reshape(n, groups, 32)
    scales = jnp.exp2(w_scales.astype(jnp.float32) - 127.0)
    w = (vals * scales[..., None]).reshape(n, -1).astype(jnp.bfloat16)
    y = jnp.dot(x, w.T, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
    return y + bias


def _kernel(x_ref, packed_ref, scales_ref, bias_ref, out_ref, k):
    packed = packed_ref[...]
    codes_lo = (packed & 0x0f).astype(jnp.uint16)
    codes_hi = (packed >> 4).astype(jnp.uint16)

    # E2M1's magnitude bits map directly to normal bf16 for codes 2..7.
    # Codes 0 and 1 are zero and 0.5 respectively.  Adding the sign bit
    # after constructing the magnitude also preserves the signed zero.
    def decode(codes):
        magnitude_codes = codes & 7
        magnitude = jnp.where(magnitude_codes < 2, magnitude_codes * 0x3f00,
                              (magnitude_codes + 252) << 6)
        bits = magnitude | ((codes & 8) << 12)
        return jax.lax.bitcast_convert_type(bits, jnp.bfloat16)

    lo = decode(codes_lo)
    hi = decode(codes_hi)
    scale_bits = scales_ref[...].astype(jnp.uint16) << 7
    scale = jax.lax.bitcast_convert_type(scale_bits, jnp.bfloat16)
    vals = jnp.stack([lo * scale, hi * scale], axis=-1)
    w = vals.reshape(vals.shape[0], k)
    x = x_ref[...].reshape(x_ref.shape[0], k)
    y = jnp.dot(x, w.T, preferred_element_type=jnp.float32)
    out_ref[...] = y.astype(jnp.bfloat16) + bias_ref[..., 0]


def _fused_small(x, w_blocks, w_scales, bias):
    tokens, k = x.shape
    n, groups, _ = w_blocks.shape
    bm = 64
    bn = 128
    interpret = jax.default_backend() != "tpu"
    return pl.pallas_call(
        lambda xr, wr, sr, br, out: _kernel(xr, wr, sr, br, out, k),
        out_shape=jax.ShapeDtypeStruct((tokens, n), jnp.bfloat16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            in_specs=[
                pl.BlockSpec((bm, groups, 32), lambda i: (0, 0, 0)),
                pl.BlockSpec((bn, groups, 16), lambda i: (i, 0, 0)),
                pl.BlockSpec((bn, groups, 1), lambda i: (i, 0, 0)),
                pl.BlockSpec((bn, 1), lambda i: (i, 0)),
            ],
            out_specs=pl.BlockSpec((bm, bn), lambda i: (0, i)),
            grid=(n // bn,),
        ),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        interpret=interpret,
    )(x.reshape(tokens, groups, 32), w_blocks,
      w_scales.reshape(n, groups, 1), bias.reshape(n, 1))


def run(x, w_blocks, w_scales, bias):
    if x.shape[0] == 64 and w_blocks.shape[0] % 128 == 0:
        return _fused_small(x, w_blocks, w_scales, bias)
    return _reference_path(x, w_blocks, w_scales, bias)

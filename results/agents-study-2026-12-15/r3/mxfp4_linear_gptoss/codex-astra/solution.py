"""MXFP4 expert projection with separate even and odd weight rows for decode."""

from jax import lax
import jax.numpy as jnp


def _expand(codes, base, half, cutoff):
    # For normal E2M1 values the top two magnitude bits are an exponent
    # biased by 1. The bottom bit is the high bit of the bf16 fraction.
    m = codes & 7
    normal = jnp.minimum(base + (m << 6), 0x7F80)
    # Below the cutoff the encoding is linear in half-units. This covers
    # signed zero, magnitude 0.5, and subnormal bf16 results at scale byte 0.
    bits = jnp.where(m < cutoff, m * half, normal)
    bits = bits | ((codes & 8) << 12)
    return lax.bitcast_convert_type(bits.astype(jnp.uint16), jnp.bfloat16)


def _unpack(w_blocks, w_scales):
    n, groups, pairs = w_blocks.shape

    # Vectorize over output channels. Each scale broadcasts over 16 bytes.
    packed = w_blocks.reshape(n, -1).T.reshape(groups, pairs, n)
    packed = packed.astype(jnp.int32)
    s = w_scales.T.astype(jnp.int32)[:, None, :]
    base = (s << 7) - 128
    # bf16 bit pattern of 0.5 * 2**(s - 127), including s = 0 and 1.
    half = jnp.where(s < 2, (s + 1) << 5, base)
    cutoff = jnp.where(s == 0, 4, 2)

    even = _expand(packed, base, half, cutoff)
    odd = _expand(packed >> 4, base, half, cutoff)
    return jnp.concatenate((even, odd), axis=0).reshape(-1, n)


def _decode(x, w_blocks, w_scales):
    # Keep the two halves contiguous. Apply the same K permutation to x,
    # which is much smaller than the weights for short token batches.
    w = _unpack(w_blocks, w_scales)
    tokens, k = x.shape
    x = x.reshape(tokens, k // 2, 2).transpose(0, 2, 1).reshape(tokens, k)
    return jnp.dot(x, w, preferred_element_type=jnp.float32)


_FP4 = jnp.array([0., .5, 1., 1.5, 2., 3., 4., 6.,
                  -0., -.5, -1., -1.5, -2., -3., -4., -6.], jnp.float32)


def _prefill(x, w_blocks, w_scales):
    # Preserve the original contraction order and activation layout for prefill.
    n, groups, _ = w_blocks.shape
    lo, hi = _FP4[w_blocks & 15], _FP4[w_blocks >> 4]
    vals = jnp.stack([lo, hi], axis=-1).reshape(n, groups, 32)
    scale = jnp.exp2(w_scales.astype(jnp.float32) - 127.0)
    w = (vals * scale[..., None]).reshape(n, -1).astype(jnp.bfloat16)
    return jnp.dot(x, w.T, preferred_element_type=jnp.float32)


def run(x, w_blocks, w_scales, bias):
    project = _decode if x.shape[0] <= 64 else _prefill
    y = project(x, w_blocks, w_scales)
    return y.astype(jnp.bfloat16) + bias

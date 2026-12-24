"""MXFP4 expert projection with direct construction of bf16 weights."""
import jax.numpy as jnp
from jax import lax


def _decode(code, base, half):
    m = code & 7
    # For m >= 2 the exponent is (scale - 1) + (m >> 1),
    # and the low bit of m is the leading fraction bit.
    normal = base + (m << 6)
    # At scale byte zero, 1 and 1.5 also land in the bf16 subnormal range.
    # At the other end, saturate exponent overflow to infinity.
    normal = jnp.minimum(jnp.maximum(normal, m << 5), 0x7f80)
    bits = jnp.where(m < 2, jnp.where(m == 0, 0, half), normal)
    bits = ((code & 8) << 12) | bits
    return lax.bitcast_convert_type(bits.astype(jnp.uint16), jnp.bfloat16)


def _weights_kn(w_blocks, w_scales):
    n, groups, _ = w_blocks.shape
    # Work across output channels. Interleaving the two nibbles then
    # affects only the rows of the RHS, leaving its wide axis intact.
    packed = w_blocks.reshape(n, -1).T.reshape(groups, 16, n).astype(jnp.int32)
    scale = w_scales.T.astype(jnp.int32)[:, None, :]
    base = (scale - 1) << 7
    # Encoding of 0.5 times the scale, including subnormals at scale 0/1.
    half = jnp.maximum(base, (scale + 1) << 5)
    lo = _decode(packed, base, half)
    hi = _decode(packed >> 4, base, half)
    return jnp.stack((lo, hi), axis=2).reshape(groups * 32, n)


def _down_weights(w_blocks, w_scales):
    # Keep the baseline's lookup and dot layout for the smaller down projection.
    table = jnp.array([0., .5, 1., 1.5, 2., 3., 4., 6.,
                       -0., -.5, -1., -1.5, -2., -3., -4., -6.], jnp.float32)
    n, groups, _ = w_blocks.shape
    lo, hi = table[w_blocks & 15], table[w_blocks >> 4]
    vals = jnp.stack((lo, hi), axis=-1).reshape(n, groups, 32)
    scale = jnp.exp2(w_scales.astype(jnp.float32) - 127.0)
    return (vals * scale[..., None]).reshape(n, -1).astype(jnp.bfloat16).T


def run(x, w_blocks, w_scales, bias):
    if w_blocks.shape[0] == 2880:
        rhs = _down_weights(w_blocks, w_scales)
    else:
        rhs = _weights_kn(w_blocks, w_scales)
    y = jnp.dot(x, rhs, preferred_element_type=jnp.float32)
    return y.astype(jnp.bfloat16) + bias

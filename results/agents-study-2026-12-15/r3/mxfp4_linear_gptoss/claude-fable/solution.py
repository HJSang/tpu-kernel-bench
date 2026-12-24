"""MXFP4 linear (gpt-oss expert weights) for TPU v7x.

Dequantization is a Pallas kernel that builds the float bit patterns with int32 arithmetic (no table
gather) and interleaves the even/odd inputs with tiny MXU permutation matmuls (exact: one nonzero term
per output); the dense matmul and bias stay on XLA's path, exactly as in the baseline.
"""
import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_FP4 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                 -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], np.float32)


def _baseline(x, w_blocks, w_scales, bias):
    n, groups, _ = w_blocks.shape
    tab = jnp.asarray(_FP4)
    lo, hi = tab[w_blocks & 0x0F], tab[w_blocks >> 4]
    vals = jnp.stack([lo, hi], axis=-1).reshape(n, groups, 32)
    w = (vals * jnp.exp2(w_scales.astype(jnp.float32) - 127.0)[..., None]).reshape(n, -1).astype(jnp.bfloat16)
    y = jnp.dot(x, w.T, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
    return y + bias


def _decode(m, sign, e2):
    """m: e2m1 magnitude code 0..7, sign: 0 or 1<<31, e2 = 2 * scale - 2  ->  bf16 value (exact)."""
    z = jnp.where(m == 1, e2, m + e2)                 # (z << 22) is the f32 pattern of FP4[m] * 2^(scale-127)
    bits = jnp.where(m == 0, 0, z << 22) | sign
    return lax.bitcast_convert_type(bits, jnp.float32).astype(jnp.bfloat16)


def _dequant_kernel(comb_ref, perm_ref, w_ref, *, chunks, k):
    c = comb_ref[...]                                 # [nb, 128 * chunks] int32: byte | (2 * scale - 2) << 8
    e2 = c >> 8
    w_even = _decode(c & 7, (c & 8) << 28, e2)        # low nibble  -> input 2i
    w_odd = _decode((c >> 4) & 7, (c & 0x80) << 24, e2)  # high nibble -> input 2i + 1
    p_even = perm_ref[0:128, :]                       # [128, 256], one at (i, 2i)
    p_odd = perm_ref[128:256, :]                      # [128, 256], one at (i, 2i + 1)
    for j in range(chunks):
        a = w_even[:, 128 * j:128 * (j + 1)]
        b = w_odd[:, 128 * j:128 * (j + 1)]
        r = (jnp.dot(a, p_even, preferred_element_type=jnp.float32)
             + jnp.dot(b, p_odd, preferred_element_type=jnp.float32)).astype(jnp.bfloat16)
        lo = 256 * j
        width = min(256, k - lo)
        if width <= 0:
            break
        if width == 256:
            w_ref[:, lo:lo + 256] = r
        else:
            w_ref[:, lo:lo + width] = r[:, :width]


def _dequantize(w_blocks, w_scales):
    n, groups, _ = w_blocks.shape
    nbytes = 16 * groups
    k = 2 * nbytes
    padded = -(-nbytes // 128) * 128
    chunks = padded // 128
    nb = next(b for b in (320, 160, 80, 40, 16, 8) if n % b == 0)

    e2 = (w_scales.astype(jnp.int32) * 2 - 2) << 8
    comb = w_blocks.astype(jnp.int32) | e2[:, :, None]
    comb = comb.reshape(n, nbytes)
    if padded != nbytes:
        comb = jnp.pad(comb, ((0, 0), (0, padded - nbytes)))

    perm = np.zeros((256, 256), np.float32)
    idx = np.arange(128)
    perm[idx, 2 * idx] = 1.0
    perm[128 + idx, 2 * idx + 1] = 1.0
    perm = jnp.asarray(perm, jnp.bfloat16)

    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        functools.partial(_dequant_kernel, chunks=chunks, k=k),
        grid=(n // nb,),
        in_specs=[pl.BlockSpec((nb, padded), lambda i: (i, 0)),
                  pl.BlockSpec((256, 256), lambda i: (0, 0))],
        out_specs=pl.BlockSpec((nb, k), lambda i: (i, 0)),
        out_shape=jax.ShapeDtypeStruct((n, k), jnp.bfloat16),
        **kwargs,
    )(comb, perm)


def run(x, w_blocks, w_scales, bias):
    n, groups, per = w_blocks.shape
    if per != 16 or n % 8 != 0:
        return _baseline(x, w_blocks, w_scales, bias)
    w = _dequantize(w_blocks, w_scales)
    y = jnp.dot(x, w.T, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
    return y + bias

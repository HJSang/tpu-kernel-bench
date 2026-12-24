"""DeepSeek-V3 interleaved YaRN RoPE for TPU v7x.

Large prefill shapes: one fused Pallas pass over q_pe (read once, written once). The MXU de-interleaves:
with constant 0/1 bf16 matrices P1, P2 (64x64), x @ P1 = [a | b] and x @ P2 = [b | a] exactly (float32
accumulation of a single non-zero product), for 8 tokens (1024 rows) per matmul. The VPU then forms
[a | b] * [cos | cos] + [b | a] * [-sin | sin] = [a*cos - b*sin | b*cos + a*sin] in float32 and rounds to
bf16 once. No strided slices, no concatenation, no intermediate HBM arrays.
Small shapes (decode, odd token counts) keep the plain XLA path of the baseline.
"""
import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

THETA = 10000.0
FACTOR = 40.0
ORIGINAL_CONTEXT = 4096.0

_TOKENS_PER_BLOCK = 64   # tokens per grid step (8192 rows of q_pe in, 8192 out)
_TOKENS_PER_MATMUL = 8   # tokens (x128 rows) per MXU matmul; must divide _TOKENS_PER_BLOCK
_MIN_KERNEL_TOKENS = 512  # below this the XLA path is kept


def _correction(rotations):
    return 64.0 * jnp.log(ORIGINAL_CONTEXT / (rotations * 2.0 * jnp.pi)) / (2.0 * jnp.log(THETA))


def _rotate(x, cos, sin):
    a, b = x[..., 0::2], x[..., 1::2]
    return jnp.concatenate([a * cos - b * sin, b * cos + a * sin], axis=-1)


def _cos_sin(positions, dim):
    j = jnp.arange(dim // 2, dtype=jnp.float32)
    pos_freqs = THETA ** (2.0 * j / dim)
    low = jnp.maximum(jnp.floor(_correction(32.0)), 0.0)
    high = jnp.minimum(jnp.ceil(_correction(1.0)), dim - 1.0)
    ramp = jnp.clip((j - low) / (high - low), 0.0, 1.0)
    inv = (1.0 / (FACTOR * pos_freqs)) * ramp + (1.0 / pos_freqs) * (1.0 - ramp)
    angle = positions.astype(jnp.float32)[:, None] * inv[None, :]
    return jnp.cos(angle).astype(jnp.bfloat16), jnp.sin(angle).astype(jnp.bfloat16)


def _permutations(dim):
    """p1[i, c] = 1 where output lane c of [a | b] reads input lane i; p2 likewise for [b | a]."""
    half = dim // 2
    i = np.arange(dim)[:, None]
    c = np.arange(dim)[None, :]
    same_pair = (i // 2) == (c % half)
    p1 = same_pair & ((i % 2) == (c // half))
    p2 = same_pair & ((i % 2) != (c // half))
    return p1.astype(np.float32), p2.astype(np.float32)


def _rope_kernel(q_ref, c_ref, s_ref, p1_ref, p2_ref, o_ref, *, tokens_per_block, tokens_per_matmul, heads):
    p1 = p1_ref[...]  # (64, 64) bf16 permutation: x @ p1 = [a | b]
    p2 = p2_ref[...]  # (64, 64) bf16 permutation: x @ p2 = [b | a]
    rows = tokens_per_matmul * heads
    for chunk in range(tokens_per_block // tokens_per_matmul):
        x = q_ref[chunk * rows:(chunk + 1) * rows, :]  # (rows, 64) bf16, interleaved pairs
        d1 = jnp.dot(x, p1, preferred_element_type=jnp.float32)  # (rows, 64) f32, exact
        d2 = jnp.dot(x, p2, preferred_element_type=jnp.float32)
        for k in range(tokens_per_matmul):
            t = chunk * tokens_per_matmul + k
            c = c_ref[t:t + 1, :]  # (1, 64) f32: [cos | cos]
            s = s_ref[t:t + 1, :]  # (1, 64) f32: [-sin | sin]
            y = d1[k * heads:(k + 1) * heads, :] * c + d2[k * heads:(k + 1) * heads, :] * s
            o_ref[t * heads:(t + 1) * heads, :] = y.astype(jnp.bfloat16)


def _rotate_q_kernel(q_pe, cos, sin):
    tokens, heads, dim = q_pe.shape
    tb = _TOKENS_PER_BLOCK
    cos32 = cos.astype(jnp.float32)
    sin32 = sin.astype(jnp.float32)
    crow = jnp.concatenate([cos32, cos32], axis=-1)   # [tokens, 64]
    srow = jnp.concatenate([-sin32, sin32], axis=-1)  # [tokens, 64]
    p1, p2 = _permutations(dim)
    interpret = False if jax.default_backend() == "tpu" else pltpu.InterpretParams()
    out = pl.pallas_call(
        functools.partial(_rope_kernel, tokens_per_block=tb, tokens_per_matmul=_TOKENS_PER_MATMUL, heads=heads),
        grid=(tokens // tb,),
        in_specs=[
            pl.BlockSpec((tb * heads, dim), lambda i: (i, 0)),
            pl.BlockSpec((tb, dim), lambda i: (i, 0)),
            pl.BlockSpec((tb, dim), lambda i: (i, 0)),
            pl.BlockSpec((dim, dim), lambda i: (0, 0)),
            pl.BlockSpec((dim, dim), lambda i: (0, 0)),
        ],
        out_specs=pl.BlockSpec((tb * heads, dim), lambda i: (i, 0)),
        out_shape=jax.ShapeDtypeStruct((tokens * heads, dim), jnp.bfloat16),
        interpret=interpret,
    )(q_pe.reshape(tokens * heads, dim), crow, srow,
      jnp.asarray(p1, dtype=jnp.bfloat16), jnp.asarray(p2, dtype=jnp.bfloat16))
    return out.reshape(tokens, heads, dim)


def _use_kernel(q_pe, k_pe):
    tokens, heads, dim = q_pe.shape
    return (
        q_pe.dtype == jnp.bfloat16
        and k_pe.dtype == jnp.bfloat16
        and dim == 64
        and heads % 16 == 0
        and tokens >= _MIN_KERNEL_TOKENS
        and tokens % _TOKENS_PER_BLOCK == 0
    )


def run(q_pe, k_pe, positions):
    dim = q_pe.shape[-1]
    cos, sin = _cos_sin(positions, dim)
    k_out = _rotate(k_pe, cos, sin)
    if _use_kernel(q_pe, k_pe):
        q_out = _rotate_q_kernel(q_pe, cos, sin)
    else:
        q_out = _rotate(q_pe, cos[:, None, :], sin[:, None, :])
    return q_out, k_out

"""DeepSeek-V3 interleaved YaRN RoPE for TPU v7x.

Prefill-sized inputs: one fused Pallas pass over q_pe.  q_pe [T,128,64] is viewed as rows of 128 lanes
(two heads per row).  The lane de-interleave (a = x[0::2], b = x[1::2]) and the placement into the
concatenated output layout are done by the MXU with a constant 0/1 permutation matrix (exact in f32
accumulation): PQ = x @ [Wp | Wq], with
    P = [a_h0 | b_h0 | a_h1 | b_h1],   Q = [b_h0 | a_h0 | b_h1 | a_h1]
and the rotation is out = P * [c c c c] + Q * [-s s -s s], rounded once to bf16.
Small / ragged token counts (decode, correctness) use the plain XLA path, which is the baseline's.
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

_HEADS = 128
_DIM = 64
_HALF = _DIM // 2
_LANES = 128                      # two heads per row
_ROWS_PER_TOKEN = _HEADS * _DIM // _LANES   # 64
_TOKENS_PER_BLOCK = 64            # 4096 rows x 128 lanes bf16 = 1 MiB per block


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


def _permutation():
    """[128, 256] 0/1 matrix: columns 0..127 select P, columns 128..255 select Q (see module doc)."""
    w = np.zeros((_LANES, 2 * _LANES), np.float32)
    for head in range(_LANES // _DIM):
        base = head * _DIM
        for j in range(_HALF):
            a_src, b_src = base + 2 * j, base + 2 * j + 1
            w[a_src, base + j] = 1.0                       # P: a in the first half
            w[b_src, base + _HALF + j] = 1.0               # P: b in the second half
            w[b_src, _LANES + base + j] = 1.0              # Q: b in the first half
            w[a_src, _LANES + base + _HALF + j] = 1.0      # Q: a in the second half
    return w


def _rope_kernel(x_ref, cs_ref, w_ref, o_ref):
    # x_ref: [tokens_per_block * 64, 128] bf16; cs_ref: [tokens_per_block, 1, 256] f32;
    # w_ref: [128, 256] bf16 permutation; o_ref like x_ref.
    pq = jnp.dot(x_ref[...], w_ref[...], preferred_element_type=jnp.float32)
    for g in range(_TOKENS_PER_BLOCK):
        r0 = g * _ROWS_PER_TOKEN
        prod = pq[r0:r0 + _ROWS_PER_TOKEN, :] * cs_ref[g]
        out = prod[:, :_LANES] + prod[:, _LANES:]
        o_ref[r0:r0 + _ROWS_PER_TOKEN, :] = out.astype(jnp.bfloat16)


def _rotate_q_pallas(q_pe, cos, sin):
    tokens = q_pe.shape[0]
    rows = _TOKENS_PER_BLOCK * _ROWS_PER_TOKEN
    x = q_pe.reshape(tokens * _ROWS_PER_TOKEN, _LANES)
    c = cos.astype(jnp.float32)
    s = sin.astype(jnp.float32)
    cs = jnp.concatenate([c, c, c, c, -s, s, -s, s], axis=-1).reshape(tokens, 1, 2 * _LANES)
    w = jnp.asarray(_permutation(), dtype=jnp.bfloat16)
    interpret = pltpu.InterpretParams() if jax.default_backend() != "tpu" else False
    out = pl.pallas_call(
        _rope_kernel,
        out_shape=jax.ShapeDtypeStruct(x.shape, jnp.bfloat16),
        grid=(tokens // _TOKENS_PER_BLOCK,),
        in_specs=[
            pl.BlockSpec((rows, _LANES), lambda i: (i, 0)),
            pl.BlockSpec((_TOKENS_PER_BLOCK, 1, 2 * _LANES), lambda i: (i, 0, 0)),
            pl.BlockSpec((_LANES, 2 * _LANES), lambda i: (0, 0)),
        ],
        out_specs=pl.BlockSpec((rows, _LANES), lambda i: (i, 0)),
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=48 * 1024 * 1024),
        interpret=interpret,
    )(x, cs, w)
    return out.reshape(tokens, _HEADS, _DIM)


def _use_kernel(q_pe):
    tokens = q_pe.shape[0]
    return (
        q_pe.shape[1:] == (_HEADS, _DIM)
        and q_pe.dtype == jnp.bfloat16
        and tokens >= 4 * _TOKENS_PER_BLOCK
        and tokens % _TOKENS_PER_BLOCK == 0
    )


def run(q_pe, k_pe, positions):
    cos, sin = _cos_sin(positions, q_pe.shape[-1])
    if _use_kernel(q_pe):
        q_out = _rotate_q_pallas(q_pe, cos, sin)
    else:
        q_out = _rotate(q_pe, cos[:, None, :], sin[:, None, :])
    return q_out, _rotate(k_pe, cos, sin)

"""Qwen3.5 partial RoPE for TPU v7x.

Large prefill shapes: one Pallas kernel streams Q and K through VMEM once.  Only the first 128-lane
column of each token slab (which holds the 64 rotary channels) is touched arithmetically; the second
column is a straight VMEM copy.  The rotation is expressed with two in-vreg lane rotations, a constant
lane select and two table multiplies:

    out = x * P + where(lane < 32, roll(x, -32), roll(x, +32)) * S
    P = [cos, cos, 1, 1]   S = [-sin, sin, 0, 0]      (four 32-lane groups)

Small shapes (decode batch, odd token counts) keep the plain-JAX baseline path.
"""
import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

THETA = 10000000.0
ROTARY_DIM = 64
F32 = jnp.float32
BF16 = jnp.bfloat16

TOKENS_PER_BLOCK = 256
MIN_PALLAS_TOKENS = 1024


def _cos_sin(positions):
    exponent = jnp.arange(0, ROTARY_DIM, 2, dtype=F32) / F32(ROTARY_DIM)
    inv_freq = F32(1.0) / F32(THETA) ** exponent
    angles = positions.astype(F32)[:, None] * inv_freq[None, :]
    return jnp.cos(angles).astype(BF16), jnp.sin(angles).astype(BF16)


def _rope_xla(x, positions):
    # Verbatim baseline path (kept for the small shapes, where it is not beaten).
    exponent = jnp.arange(0, ROTARY_DIM, 2, dtype=F32) / F32(ROTARY_DIM)
    inv_freq = F32(1.0) / F32(THETA) ** exponent
    angles = positions.astype(F32)[:, None, None] * inv_freq[None, None, :]
    cos, sin = jnp.cos(angles).astype(BF16), jnp.sin(angles).astype(BF16)
    x1, x2 = x[..., :32], x[..., 32:64]
    first = (x1 * cos).astype(BF16) - (x2 * sin).astype(BF16)
    second = (x2 * cos).astype(BF16) + (x1 * sin).astype(BF16)
    return jnp.concatenate([first.astype(BF16), second.astype(BF16), x[..., 64:]], axis=-1)


def _rope_kernel(q_ref, k_ref, t_ref, qo_ref, ko_ref, *, tokens, q_heads, k_heads):
    # q_ref: [tokens, q_heads, 256] bf16.  k_ref: [tokens // 4, 4 * k_heads, 256] bf16 (four tokens per
    # slab, so every rotated value is a whole number of (8, 128) f32 vregs).  t_ref: [tokens, 256] f32.
    k_rows = 4 * k_heads
    q_low = lax.broadcasted_iota(jnp.int32, (q_heads, 128), 1) < 32
    k_low = lax.broadcasted_iota(jnp.int32, (k_rows, 128), 1) < 32
    k_row = lax.broadcasted_iota(jnp.int32, (k_rows, 128), 0)
    k_tok0 = k_row < k_heads
    k_tok01 = k_row < 2 * k_heads
    k_tok2 = k_row < 3 * k_heads

    def rotate(x_ref, o_ref, i, low, p, s):
        x = x_ref[i, :, 0:128].astype(F32)
        swapped = jnp.where(low, pltpu.roll(x, 96, 1), pltpu.roll(x, 32, 1))
        o_ref[i, :, 0:128] = (x * p + swapped * s).astype(BF16)

    def per_token(a, b, c, d):
        return jnp.where(k_tok01, jnp.where(k_tok0, a, b), jnp.where(k_tok2, c, d))

    for j in range(tokens // 4):
        ps, ss = [], []
        for t in range(4 * j, 4 * j + 4):
            p = t_ref[t:t + 1, 0:128]      # [cos, cos, 1, 1]
            s = t_ref[t:t + 1, 128:256]    # [-sin, sin, 0, 0]
            rotate(q_ref, qo_ref, t, q_low, p, s)
            ps.append(p)
            ss.append(s)
        rotate(k_ref, ko_ref, j, k_low, per_token(*ps), per_token(*ss))

    # Channels 128..255 pass through untouched.
    qo_ref[:, :, 128:256] = q_ref[:, :, 128:256]
    ko_ref[:, :, 128:256] = k_ref[:, :, 128:256]


def _rope_pallas(q, k, positions, tb):
    tokens, q_heads, dim = q.shape
    k_heads = k.shape[1]
    cos, sin = _cos_sin(positions)
    cos, sin = cos.astype(F32), sin.astype(F32)
    ones, zeros = jnp.ones_like(cos), jnp.zeros_like(cos)
    table = jnp.concatenate([cos, cos, ones, ones, -sin, sin, zeros, zeros], axis=1)  # [T, 256] f32

    # VMEM: double-buffered q/k blocks in and out are about 20 MiB at 256 tokens per block (counting
    # bf16 slabs padded to 16-row tiles); the explicit limit only leaves headroom.
    kwargs = {"compiler_params": pltpu.CompilerParams(vmem_limit_bytes=48 * 1024 * 1024)}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    k4 = k.reshape(tokens // 4, 4 * k_heads, dim)
    q_out, k4_out = pl.pallas_call(
        functools.partial(_rope_kernel, tokens=tb, q_heads=q_heads, k_heads=k_heads),
        grid=(tokens // tb,),
        in_specs=[
            pl.BlockSpec((tb, q_heads, dim), lambda i: (i, 0, 0)),
            pl.BlockSpec((tb // 4, 4 * k_heads, dim), lambda i: (i, 0, 0)),
            pl.BlockSpec((tb, 256), lambda i: (i, 0)),
        ],
        out_specs=[
            pl.BlockSpec((tb, q_heads, dim), lambda i: (i, 0, 0)),
            pl.BlockSpec((tb // 4, 4 * k_heads, dim), lambda i: (i, 0, 0)),
        ],
        out_shape=[
            jax.ShapeDtypeStruct(q.shape, q.dtype),
            jax.ShapeDtypeStruct(k4.shape, k.dtype),
        ],
        **kwargs,
    )(q, k4, table)
    return q_out, k4_out.reshape(k.shape)


def run(q, k, positions):
    tokens = q.shape[0]
    if (tokens >= MIN_PALLAS_TOKENS and tokens % TOKENS_PER_BLOCK == 0
            and q.shape[1] % 8 == 0 and (4 * k.shape[1]) % 8 == 0
            and q.shape[2] == 256 and k.shape[2] == 256):
        q_out, k_out = _rope_pallas(q, k, positions, TOKENS_PER_BLOCK)
        return q_out, k_out
    return _rope_xla(q, positions), _rope_xla(k, positions)

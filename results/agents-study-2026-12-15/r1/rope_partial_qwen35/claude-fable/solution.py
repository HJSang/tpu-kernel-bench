"""Qwen3.5 partial RoPE for TPU v7x.

Prefill-sized inputs: q goes through one Pallas kernel that works on whole 128-lane tiles (no 32-lane
slices or concatenates): out_lo = x*C + roll(x,-32)*S1 + roll(x,+32)*S2 on the first lane tile, with
per-token rows C=[cos,cos,1,1], S1=[-sin,0,0,0], S2=[0,sin,0,0]; the second lane tile is copied.
The tables come from dense elementwise XLA ops on a [T,128] array. k (1/7 of the data) and the small
shapes keep the plain XLA path of the baseline.
"""
import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

THETA = 10000000.0
ROTARY_DIM = 64
F32 = jnp.float32
BF16 = jnp.bfloat16
TB = 256  # tokens per kernel block


def _inv_freq():
    exponent = jnp.arange(0, ROTARY_DIM, 2, dtype=F32) / F32(ROTARY_DIM)
    return F32(1.0) / F32(THETA) ** exponent


def _rope_xla(x, cos, sin):
    x1, x2 = x[..., :32], x[..., 32:64]
    first = (x1 * cos).astype(BF16) - (x2 * sin).astype(BF16)
    second = (x2 * cos).astype(BF16) + (x1 * sin).astype(BF16)
    return jnp.concatenate([first.astype(BF16), second.astype(BF16), x[..., 64:]], axis=-1)


def _baseline(q, k, positions):
    angles = positions.astype(F32)[:, None, None] * _inv_freq()[None, None, :]
    cos, sin = jnp.cos(angles).astype(BF16), jnp.sin(angles).astype(BF16)
    return _rope_xla(q, cos, sin), _rope_xla(k, cos, sin)


def _q_kernel(c_ref, s1_ref, s2_ref, q_ref, o_ref):
    # c/s1/s2: [TB,128] f32 (one row per token); q/o: [TB,24,256] bf16.
    for t in range(TB):
        c = c_ref[t:t + 1, :]
        s1 = s1_ref[t:t + 1, :]
        s2 = s2_ref[t:t + 1, :]
        x = q_ref[t, :, 0:128].astype(F32)          # [24,128]
        xa = pltpu.roll(x, 96, 1)                    # lane i <- x[i+32]
        xb = pltpu.roll(x, 32, 1)                    # lane i <- x[i-32]
        y = x * c + xa * s1 + xb * s2
        o_ref[t, :, 0:128] = y.astype(BF16)
        o_ref[t, :, 128:256] = q_ref[t, :, 128:256]


def _rope_q_pallas(q, c, s1, s2):
    tokens = q.shape[0]
    tab = pl.BlockSpec((TB, 128), lambda i: (i, 0))
    blk = pl.BlockSpec((TB, 24, 256), lambda i: (i, 0, 0))
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        _q_kernel,
        grid=(tokens // TB,),
        in_specs=[tab, tab, tab, blk],
        out_specs=blk,
        out_shape=jax.ShapeDtypeStruct(q.shape, q.dtype),
        **kwargs,
    )(c, s1, s2, q)


def _tables(positions):
    inv = _inv_freq()
    w = jnp.concatenate([inv, inv, jnp.zeros((64,), F32)])           # [128]
    ang = positions.astype(F32)[:, None] * w[None, :]                # [T,128], dense
    cosb = jnp.cos(ang).astype(BF16)                                 # [cos, cos, 1, 1]
    sinb = jnp.sin(ang).astype(BF16)                                 # [sin, sin, 0, 0]
    m1 = np.zeros((1, 128), np.float32)
    m1[0, :32] = -1.0
    m2 = np.zeros((1, 128), np.float32)
    m2[0, 32:64] = 1.0
    c = cosb.astype(F32)
    s = sinb.astype(F32)
    return cosb, sinb, c, s * m1, s * m2


def run(q, k, positions):
    tokens = q.shape[0]
    if tokens < 1024 or tokens % TB != 0 or q.shape[1:] != (24, 256):
        return _baseline(q, k, positions)
    cosb, sinb, c, s1, s2 = _tables(positions)
    q_out = _rope_q_pallas(q, c, s1, s2)
    k_out = _rope_xla(k, cosb[:, None, :32], sinb[:, None, :32])
    return q_out, k_out

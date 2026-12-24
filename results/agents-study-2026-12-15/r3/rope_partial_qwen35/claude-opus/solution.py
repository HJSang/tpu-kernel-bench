"""Qwen3.5 partial RoPE as a single fused Pallas TPU kernel.

q/k are viewed lane-dense as [T, H*256]; every head's first 128-lane tile holds the 64 rotary
channels (rotated with two lane rolls + select), the second tile is copied through.  cos/sin are
computed in-kernel from positions (Cody-Waite range reduction + minimax polynomials, ~1e-7 abs error).
"""
import functools
import math

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

THETA = 10000000.0
ROTARY_DIM = 64
HEAD_DIM = 256
F32 = np.float32


# pi/2 as a sum of f32 parts with <=6 significant bits (k < 2^18 => k*part exact in f32).
_PIO2 = [1.5625, 0.00830078125, -4.410743713378906e-06, -4.377216100692749e-08, 6.07710062827671e-11]
_EXP = np.arange(0, ROTARY_DIM, 2, dtype=F32) / F32(ROTARY_DIM)
_INV_FREQ = (F32(1.0) / F32(THETA) ** _EXP).astype(F32)          # [32], exactly as HF/reference
_INV_LANE = np.zeros((8, 128), F32)
_INV_LANE[:, :64] = np.concatenate([_INV_FREQ, _INV_FREQ])[None]


def _sincos(a):
    k = jnp.floor(a * F32(2.0 / math.pi) + F32(0.5))
    r = a
    for c in _PIO2:
        r = r - k * F32(c)
    z = r * r
    s = ((F32(-1.9515295891e-4) * z + F32(8.3321608736e-3)) * z + F32(-1.6666654611e-1)) * z * r + r
    c = (((F32(2.443315711809948e-5) * z + F32(-1.388731625493765e-3)) * z + F32(4.166664568298827e-2))
         * z * z - F32(0.5) * z + F32(1.0))
    q = k.astype(jnp.int32) & 3
    sn = jnp.where(q == 0, s, jnp.where(q == 1, c, jnp.where(q == 2, -s, -c)))
    cs = jnp.where(q == 0, c, jnp.where(q == 1, -s, jnp.where(q == 2, -c, s)))
    return sn, cs


def _kernel(pos_ref, inv_ref, q_ref, k_ref, qo_ref, ko_ref, *, hq, hk):
    tt = q_ref.shape[0]
    lane = jax.lax.broadcasted_iota(jnp.int32, (tt, 128), 1)
    ang = pos_ref[...].astype(jnp.float32) * inv_ref[0:1, :]          # (tt,128)
    sn, cs = _sincos(ang)
    cos_t = cs.astype(jnp.bfloat16)
    sin_t = jnp.where(lane < 32, -sn, sn).astype(jnp.bfloat16)
    lo32 = lane < 32
    lo64 = lane < 64

    def rope_heads(x_ref, o_ref, nh):
        for h in range(nh):
            b = h * HEAD_DIM
            x = x_ref[:, b:b + 128]
            rot = jnp.where(lo32, pltpu.roll(x, 96, 1), pltpu.roll(x, 32, 1))
            y = (x * cos_t) + (rot * sin_t)
            o_ref[:, b:b + 128] = jnp.where(lo64, y, x)
            o_ref[:, b + 128:b + HEAD_DIM] = x_ref[:, b + 128:b + HEAD_DIM]

    rope_heads(q_ref, qo_ref, hq)
    rope_heads(k_ref, ko_ref, hk)


def run(q, k, positions):
    T, hq, d = q.shape
    hk = k.shape[1]
    q2 = q.reshape(T, hq * d)
    k2 = k.reshape(T, hk * d)
    pos = positions.astype(jnp.int32).reshape(T, 1)
    inv = jnp.asarray(_INV_LANE)
    if T % 256 == 0:
        tt = 256
    elif T <= 512:
        tt = T
    else:
        tt = 256
    grid = (pl.cdiv(T, tt),)
    kw = {}
    if jax.default_backend() != "tpu":
        kw["interpret"] = pltpu.InterpretParams()
    qo, ko = pl.pallas_call(
        functools.partial(_kernel, hq=hq, hk=hk),
        grid=grid,
        in_specs=[
            pl.BlockSpec((tt, 1), lambda i: (i, 0)),
            pl.BlockSpec((8, 128), lambda i: (0, 0)),
            pl.BlockSpec((tt, hq * d), lambda i: (i, 0)),
            pl.BlockSpec((tt, hk * d), lambda i: (i, 0)),
        ],
        out_specs=[
            pl.BlockSpec((tt, hq * d), lambda i: (i, 0)),
            pl.BlockSpec((tt, hk * d), lambda i: (i, 0)),
        ],
        out_shape=[
            jax.ShapeDtypeStruct((T, hq * d), q.dtype),
            jax.ShapeDtypeStruct((T, hk * d), k.dtype),
        ],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",),
                                             vmem_limit_bytes=48 * 1024 * 1024),
        **kw,
    )(pos, inv, q2, k2)
    return qo.reshape(T, hq, d), ko.reshape(T, hk, d)

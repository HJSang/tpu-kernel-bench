"""Qwen3.5 partial RoPE as one Pallas TPU kernel.

Q and K keep their native [T, H, 256] layouts (no wrapper reshapes, which would be relayout copies on
TPU). Positions are scalar-prefetched to SMEM; cos/sin tables are computed in-kernel, 8 tokens per
(8,128) vreg, with a Cody-Waite range reduction accurate far beyond bf16. Per token, the rotary
128-lane half of every head is rotated with lane rolls and bf16 arithmetic (same rounding as HF);
lanes 128..255 are copied through.
"""
import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

THETA = 10000000.0
ROTARY_DIM = 64
F32 = jnp.float32
BF16 = jnp.bfloat16

# inv_freq exactly as HF / the reference computes it in float32.
_EXP = np.arange(0, ROTARY_DIM, 2, dtype=np.float32) / np.float32(ROTARY_DIM)
_INV = (np.float32(1.0) / np.float32(THETA) ** _EXP).astype(np.float32)
# lane l of a 128-lane chunk: frequency l % 32 for l < 64, 0 (cos=1, sin=0) for the pass-through lanes.
_INV128 = np.concatenate([_INV, _INV, np.zeros(64, np.float32)]).reshape(1, 128)
# sign folded into sin: rotate_half gives -x2*sin on the first half, +x1*sin on the second.
_SGN128 = np.concatenate([-np.ones(32, np.float32), np.ones(96, np.float32)]).reshape(1, 128)


def _split6(v, n):
    """Split v into n float32 chunks of 6 significant bits plus a float32 remainder."""
    parts = []
    rem = float(v)
    for _ in range(n):
        e = np.floor(np.log2(abs(rem)))
        q = 2.0 ** (e - 5)
        c = np.floor(rem / q) * q
        parts.append(float(np.float32(c)))
        rem -= c
    parts.append(float(np.float32(rem)))
    return parts


_C1, _C2, _C3, _C4 = _split6(np.pi / 2, 3)
_TWO_OVER_PI = float(np.float32(2.0 / np.pi))


def _sincos(a):
    """float32 sin(a), cos(a) for 0 <= a < 2**18 (abs error ~1e-7)."""
    kf = jnp.floor(a * _TWO_OVER_PI + 0.5)
    r = a - kf * _C1
    r = r - kf * _C2
    r = r - kf * _C3
    r = r - kf * _C4
    z = r * r
    s = r + r * z * (-1.6666654611e-1 + z * (8.3321608736e-3 + z * (-1.9515295891e-4)))
    c = 1.0 - 0.5 * z + z * z * (4.166664568298827e-2 + z * (-1.388731625493765e-3 + z * 2.443315711809948e-5))
    q = kf.astype(jnp.int32) & 3
    sin = jnp.where(q == 0, s, jnp.where(q == 1, c, jnp.where(q == 2, -s, -c)))
    cos = jnp.where(q == 0, c, jnp.where(q == 1, -s, jnp.where(q == 2, -c, s)))
    return sin, cos


def _rope_tile(x, cb, sb, lane_lo):
    """x [H,128] bf16 (rotary chunk of one token), cb/sb [H,128] bf16 tables."""
    x32 = x.astype(F32)
    r = jnp.where(lane_lo, pltpu.roll(x32, 96, 1), pltpu.roll(x32, 32, 1)).astype(BF16)
    return x * cb + r * sb


def _kernel(pos_ref, inv_ref, sgn_ref, q_ref, k_ref, qo_ref, ko_ref, *, tt, hq, hk):
    i = pl.program_id(0)
    # pass-through lanes, whole block at once
    qo_ref[:, :, 128:] = q_ref[:, :, 128:]
    ko_ref[:, :, 128:] = k_ref[:, :, 128:]

    inv = inv_ref[...]
    sgn = sgn_ref[...]
    rows = lax.broadcasted_iota(jnp.int32, (8, 128), 0)
    lane_q = lax.broadcasted_iota(jnp.int32, (hq, 128), 1) < 32
    lane_k = lax.broadcasted_iota(jnp.int32, (hk, 128), 1) < 32

    def group(g, carry):
        base = i * tt + g * 8
        p = jnp.zeros((8, 128), jnp.int32)
        for j in range(8):
            p = jnp.where(rows == j, pos_ref[base + j], p)
        sin, cos = _sincos(p.astype(F32) * inv)
        cos = cos.astype(BF16).astype(F32)
        sin = sin.astype(BF16).astype(F32) * sgn
        for j in range(8):
            t = g * 8 + j
            c1 = cos[j:j + 1, :]
            s1 = sin[j:j + 1, :]
            cq = jnp.broadcast_to(c1, (hq, 128)).astype(BF16)
            sq = jnp.broadcast_to(s1, (hq, 128)).astype(BF16)
            qo_ref[t, :, 0:128] = _rope_tile(q_ref[t, :, 0:128], cq, sq, lane_q)
            ck = jnp.broadcast_to(c1, (hk, 128)).astype(BF16)
            sk = jnp.broadcast_to(s1, (hk, 128)).astype(BF16)
            ko_ref[t, :, 0:128] = _rope_tile(k_ref[t, :, 0:128], ck, sk, lane_k)
        return carry

    lax.fori_loop(0, tt // 8, group, 0)


def _rope_xla(x, positions):
    angles = positions.astype(F32)[:, None, None] * jnp.asarray(_INV)[None, None, :]
    cos, sin = jnp.cos(angles).astype(BF16), jnp.sin(angles).astype(BF16)
    x1, x2 = x[..., :32], x[..., 32:64]
    first = (x1 * cos).astype(BF16) - (x2 * sin).astype(BF16)
    second = (x2 * cos).astype(BF16) + (x1 * sin).astype(BF16)
    return jnp.concatenate([first.astype(BF16), second.astype(BF16), x[..., 64:]], axis=-1)


def run(q, k, positions):
    T, hq, d = q.shape
    hk = k.shape[1]
    if T % 8 != 0 or d != 256:
        return _rope_xla(q, positions), _rope_xla(k, positions)
    tt = 256 if T % 256 == 0 else (32 if T % 32 == 0 else 8)
    tt = min(tt, T)
    if T == 64:
        tt = 32
    grid = (T // tt,)
    kw = {}
    if jax.default_backend() != "tpu":
        kw["interpret"] = pltpu.InterpretParams()
    out = pl.pallas_call(
        functools.partial(_kernel, tt=tt, hq=hq, hk=hk),
        out_shape=(jax.ShapeDtypeStruct(q.shape, q.dtype), jax.ShapeDtypeStruct(k.shape, k.dtype)),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=grid,
            in_specs=[
                pl.BlockSpec((1, 128), lambda i, p: (0, 0)),
                pl.BlockSpec((1, 128), lambda i, p: (0, 0)),
                pl.BlockSpec((tt, hq, d), lambda i, p: (i, 0, 0)),
                pl.BlockSpec((tt, hk, d), lambda i, p: (i, 0, 0)),
            ],
            out_specs=[
                pl.BlockSpec((tt, hq, d), lambda i, p: (i, 0, 0)),
                pl.BlockSpec((tt, hk, d), lambda i, p: (i, 0, 0)),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",), vmem_limit_bytes=48 * 1024 * 1024),
        **kw,
    )(positions, jnp.asarray(_INV128), jnp.asarray(_SGN128), q, k)
    return out

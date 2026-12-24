"""Qwen3.5 partial RoPE as one lane-dense Pallas TPU kernel over q and k.

q [T,24,256] -> [T,6144], k [T,4,256] -> [T,1024] (free reshapes). Each head's first 128
lanes are processed as one vreg column: lanes 0..63 rotate, lanes 64..127 get cos=1, sin=0
so they pass through; lanes 128..255 of each head are copied.  The cos/sin tables (exact
float32 angles, bf16 values, sign of rotate_half folded into sin) are a tiny XLA fusion.
"""
import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

THETA = 10000000.0
ROTARY_DIM = 64
HEAD = 256
F32 = jnp.float32
BF16 = jnp.bfloat16

_exponent = np.arange(0, ROTARY_DIM, 2, dtype=np.float32) / np.float32(ROTARY_DIM)
_INV_FREQ = (np.float32(1.0) / np.float32(THETA) ** _exponent).astype(np.float32)  # [32]
# Per-lane frequency over a 128-lane slab: lanes 0..63 -> inv_freq[lane % 32], others 0.
_LANE_FREQ = np.zeros((128,), np.float32)
_LANE_FREQ[:64] = np.concatenate([_INV_FREQ, _INV_FREQ])
_LANE_SIGN = np.zeros((128,), np.float32)
_LANE_SIGN[:32] = -1.0
_LANE_SIGN[32:64] = 1.0
_LANE_ROT = np.zeros((128,), np.float32)
_LANE_ROT[:64] = 1.0


def _tables(positions):
    angles = positions.astype(F32)[:, None] * jnp.asarray(_LANE_FREQ)[None, :]  # exact f32 products
    rot = jnp.asarray(_LANE_ROT)[None, :] > 0
    cos = jnp.where(rot, jnp.cos(angles), F32(1.0)).astype(BF16)
    sin = (jnp.sin(angles).astype(BF16).astype(F32) * jnp.asarray(_LANE_SIGN)[None, :]).astype(BF16)
    return cos, sin


def _kernel(cos_ref, sin_ref, q_ref, k_ref, qo_ref, ko_ref, *, rows, chunk):
    lane = jax.lax.broadcasted_iota(jnp.int32, (chunk, 128), 1)
    first_half = lane < 32

    def do_heads(x_ref, o_ref, nheads, r, c, s):
        for h in range(nheads):
            base = h * HEAD
            x = x_ref[pl.ds(r, chunk), base:base + 128]
            fwd = pltpu.roll(x, 96, 1)   # x[i+32]
            bwd = pltpu.roll(x, 32, 1)   # x[i-32]
            rot = jnp.where(first_half, fwd, bwd)
            o_ref[pl.ds(r, chunk), base:base + 128] = x * c + rot * s
            o_ref[pl.ds(r, chunk), base + 128:base + HEAD] = x_ref[pl.ds(r, chunk), base + 128:base + HEAD]

    def body(i, carry):
        r = pl.multiple_of(i * chunk, chunk)
        c = cos_ref[pl.ds(r, chunk), :]
        s = sin_ref[pl.ds(r, chunk), :]
        do_heads(q_ref, qo_ref, q_ref.shape[1] // HEAD, r, c, s)
        do_heads(k_ref, ko_ref, k_ref.shape[1] // HEAD, r, c, s)
        return carry

    jax.lax.fori_loop(0, rows // chunk, body, 0)


def _pick_rows(t):
    for tb in (256, 128, 64, 32, 16):
        if t % tb == 0 and t >= tb:
            return tb
    return t


def run(q, k, positions):
    t, hq, d = q.shape
    hk = k.shape[1]
    cos, sin = _tables(positions)
    q2 = q.reshape(t, hq * d)
    k2 = k.reshape(t, hk * d)
    tb = _pick_rows(t)
    chunk = 16 if tb % 16 == 0 else tb
    kw = {}
    if jax.default_backend() != "tpu":
        kw["interpret"] = pltpu.InterpretParams()
    qo, ko = pl.pallas_call(
        functools.partial(_kernel, rows=tb, chunk=chunk),
        grid=(t // tb,),
        in_specs=[
            pl.BlockSpec((tb, 128), lambda i: (i, 0)),
            pl.BlockSpec((tb, 128), lambda i: (i, 0)),
            pl.BlockSpec((tb, hq * d), lambda i: (i, 0)),
            pl.BlockSpec((tb, hk * d), lambda i: (i, 0)),
        ],
        out_specs=[
            pl.BlockSpec((tb, hq * d), lambda i: (i, 0)),
            pl.BlockSpec((tb, hk * d), lambda i: (i, 0)),
        ],
        out_shape=[
            jax.ShapeDtypeStruct((t, hq * d), q.dtype),
            jax.ShapeDtypeStruct((t, hk * d), k.dtype),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",), vmem_limit_bytes=48 * 1024 * 1024),
        **kw,
    )(cos, sin, q2, k2)
    return qo.reshape(t, hq, d), ko.reshape(t, hk, d)

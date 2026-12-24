"""Fused Llama-3.1 RoPE: one Pallas TPU kernel for q and k.

q/k are viewed as [tokens, heads*128] (free reshape), so each head is an aligned 128-lane column
block and the per-token cos/sin tile [tT, 128] lines up with it without any broadcast. cos/sin are
computed in-kernel (f32, explicit 2*pi range reduction, then cast to bf16) and the rotation is done
in bf16 exactly like the eager reference: bf16(bf16(x*cos) + bf16(roll(x,64)*sin_signed)).
"""
import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

D = 128
HALF = 64


def _inv_freq_np():
    exponent = np.arange(0, D, 2, dtype=np.float32) / np.float32(D)
    inv0 = np.float32(1.0) / (np.asarray(500000.0, np.float32) ** exponent)
    wavelength = np.float32(2 * np.pi) / inv0
    scaled_low = np.where(wavelength > 8192.0, inv0 / np.float32(8.0), inv0)
    smooth = (np.float32(8192.0) / wavelength - np.float32(1.0)) / np.float32(3.0)
    smoothed = (np.float32(1) - smooth) * scaled_low / np.float32(8.0) + smooth * scaled_low
    medium = (wavelength >= 2048.0) & (wavelength <= 8192.0)
    inv = np.where(medium, smoothed, scaled_low).astype(np.float32)
    return np.concatenate([inv, inv]).astype(np.float32)


def _split_const(v, bits):
    m, e = np.frexp(v)
    return np.float32(np.ldexp(np.floor(np.ldexp(m, bits)), e - bits))


_TWO_PI = 2.0 * np.pi
_C1 = _split_const(_TWO_PI, 9)
_C2 = _split_const(_TWO_PI - float(_C1), 9)
_C3 = np.float32(_TWO_PI - float(_C1) - float(_C2))
_INV_TWO_PI = np.float32(1.0 / _TWO_PI)


def _rope_kernel(pos_ref, inv_ref, q_ref, k_ref, qo_ref, ko_ref, *, hq, hk):
    pos = pos_ref[...].astype(jnp.float32)            # [tT, 1]
    ang = pos * inv_ref[...]                          # [tT, 128] f32, same rounding as reference
    n = jnp.round(ang * _INV_TWO_PI)
    r = ((ang - n * _C1) - n * _C2) - n * _C3          # |r| <= ~pi
    lane = jax.lax.broadcasted_iota(jnp.int32, r.shape, 1)
    lo = lane < HALF
    # One transcendental: lanes < 64 hold cos(a) = sin(a + pi/2), lanes >= 64 hold sin(a).
    f = jnp.sin(r + jnp.where(lo, np.float32(np.pi / 2), np.float32(0.0))).astype(jnp.bfloat16)
    fr = pltpu.roll(f, HALF, 1)                       # halves swapped
    cos = jnp.where(lo, f, fr)
    sin_s = jnp.where(lo, -fr, f)                     # rotate_half sign folded into sin

    def apply(x_ref, o_ref, heads):
        for h in range(heads):
            x = x_ref[:, h * D:(h + 1) * D]
            xr = pltpu.roll(x, HALF, 1)
            o_ref[:, h * D:(h + 1) * D] = x * cos + xr * sin_s

    apply(q_ref, qo_ref, hq)
    apply(k_ref, ko_ref, hk)


def _pick_tile(t):
    if t <= 512:
        return t
    for tt in (512, 256, 128, 64, 32, 16, 8):
        if t % tt == 0:
            return tt
    return None


def _rope(q2, k2, pos2, tt, hq, hk):
    t = q2.shape[0]
    inv = jnp.asarray(_inv_freq_np()).reshape(1, D)
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    grid = (pl.cdiv(t, tt),)
    return pl.pallas_call(
        functools.partial(_rope_kernel, hq=hq, hk=hk),
        grid=grid,
        in_specs=[
            pl.BlockSpec((tt, 1), lambda i: (i, 0)),
            pl.BlockSpec((1, D), lambda i: (0, 0)),
            pl.BlockSpec((tt, hq * D), lambda i: (i, 0)),
            pl.BlockSpec((tt, hk * D), lambda i: (i, 0)),
        ],
        out_specs=[
            pl.BlockSpec((tt, hq * D), lambda i: (i, 0)),
            pl.BlockSpec((tt, hk * D), lambda i: (i, 0)),
        ],
        out_shape=[
            jax.ShapeDtypeStruct((t, hq * D), q2.dtype),
            jax.ShapeDtypeStruct((t, hk * D), k2.dtype),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=48 * 1024 * 1024,
        ),
        **kwargs,
    )(pos2, inv, q2, k2)


def run(q, k, positions):
    t, hq, d = q.shape
    hk = k.shape[1]
    assert d == D
    tt = _pick_tile(t)
    if tt is None:
        tt = 256  # ragged last block: Pallas masks the out-of-range rows
    q2 = q.reshape(t, hq * D)
    k2 = k.reshape(t, hk * D)
    pos2 = positions.astype(jnp.int32).reshape(t, 1)
    qo, ko = _rope(q2, k2, pos2, tt, hq, hk)
    return qo.reshape(t, hq, D), ko.reshape(t, hk, D)

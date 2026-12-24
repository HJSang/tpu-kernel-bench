"""Llama-3.1 RoPE as one fused Pallas TPU kernel.

cos/sin are computed in-kernel (custom Cody-Waite range reduction + Cephes polynomials, all f32
VPU ops) from positions, so a call is a single pass over q and k: read once, write once.
"""
import math

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

THETA = 500000.0
DIM = 128


def _inv_freq_np():
    # Exactly the reference's float32 computation.
    exponent = np.arange(0, DIM, 2, dtype=np.float32) / DIM
    inv0 = np.float32(1.0) / (np.asarray(THETA, np.float32) ** exponent)
    wavelength = np.float32(2 * np.pi) / inv0
    scaled_low = np.where(wavelength > 8192.0, inv0 / 8.0, inv0)
    smooth = (8192.0 / wavelength - 1.0) / 3.0
    smoothed = (1 - smooth) * scaled_low / 8.0 + smooth * scaled_low
    medium = (wavelength >= 2048.0) & (wavelength <= 8192.0)
    inv = np.where(medium, smoothed, scaled_low).astype(np.float32)
    return np.concatenate([inv, inv]).reshape(1, DIM)


INV_FREQ = _inv_freq_np()


def _split_pio2(parts=4, bits=7):
    """pi/2 as a sum of float32 pieces with `bits` significant bits each (k*piece exact)."""
    rem = math.pi / 2
    out = []
    for _ in range(parts):
        e = math.floor(math.log2(abs(rem)))
        scale = 2.0 ** (bits - 1 - e)
        c = round(rem * scale) / scale
        out.append(float(np.float32(c)))
        rem -= c
    out.append(float(np.float32(rem)))
    return out


PIO2 = _split_pio2()
TWO_OVER_PI = float(np.float32(2 / math.pi))


def _cos_sin(a):
    """float32 cos(a), sin(a) for a >= 0 (up to ~2e5) with VPU-only ops."""
    kf = jnp.floor(a * TWO_OVER_PI + 0.5)
    r = a
    for c in PIO2:
        r = r - kf * c
    q = kf.astype(jnp.int32) & 3
    z = r * r
    s = r + r * z * (-1.6666654611e-1 + z * (8.3321608736e-3 + z * -1.9515295891e-4))
    c = 1.0 - 0.5 * z + z * z * (4.166664568298827e-2 + z * (-1.388731625493765e-3
                                                             + z * 2.443315711809948e-5))
    swap = (q & 1) == 1
    cos_v = jnp.where(swap, s, c)
    sin_v = jnp.where(swap, c, s)
    cos_v = jnp.where((q == 1) | (q == 2), -cos_v, cos_v)
    sin_v = jnp.where(q >= 2, -sin_v, sin_v)
    return cos_v, sin_v


def _kernel(pos_ref, inv_ref, q_ref, k_ref, qo_ref, ko_ref):
    ang = pos_ref[...].astype(jnp.float32) * inv_ref[...]          # (tb, 128) f32
    cos_f, sin_f = _cos_sin(ang)
    lane = jax.lax.broadcasted_iota(jnp.int32, ang.shape, 1)
    sin_f = jnp.where(lane < DIM // 2, -sin_f, sin_f)                # folds rotate_half's sign
    cos_b = cos_f.astype(jnp.bfloat16)[:, None, :]
    sin_b = sin_f.astype(jnp.bfloat16)[:, None, :]

    def rot(x_ref, o_ref):
        x = x_ref[...]
        xr = pltpu.roll(x, DIM // 2, 2)
        o_ref[...] = (x * cos_b + xr * sin_b).astype(o_ref.dtype)

    rot(q_ref, qo_ref)
    rot(k_ref, ko_ref)


def run(q, k, positions):
    t, hq, d = q.shape
    hk = k.shape[1]
    tb = t if t <= 256 else 256
    grid = (pl.cdiv(t, tb),)
    pos2 = positions.reshape(t, 1)
    inv = jnp.asarray(INV_FREQ)
    kw = {}
    if jax.default_backend() != "tpu":
        kw["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        _kernel,
        grid=grid,
        in_specs=[
            pl.BlockSpec((tb, 1), lambda i: (i, 0)),
            pl.BlockSpec((1, d), lambda i: (0, 0)),
            pl.BlockSpec((tb, hq, d), lambda i: (i, 0, 0)),
            pl.BlockSpec((tb, hk, d), lambda i: (i, 0, 0)),
        ],
        out_specs=[
            pl.BlockSpec((tb, hq, d), lambda i: (i, 0, 0)),
            pl.BlockSpec((tb, hk, d), lambda i: (i, 0, 0)),
        ],
        out_shape=[
            jax.ShapeDtypeStruct(q.shape, q.dtype),
            jax.ShapeDtypeStruct(k.shape, k.dtype),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=48 * 1024 * 1024,
        ),
        **kw,
    )(pos2, inv, q, k)

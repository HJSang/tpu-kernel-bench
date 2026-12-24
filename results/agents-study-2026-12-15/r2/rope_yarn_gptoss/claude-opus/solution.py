"""gpt-oss YaRN RoPE as one fused Pallas TPU kernel.

q is viewed as [T, 4096] and k as [T, 512] (free reshapes); every 128-lane column holds two heads in
split-half layout. For each 32-token sub-block the kernel computes cos/sin once on a [32, 128] tile
(lane l uses frequency l % 32), then rotates each 128-lane column of q and k with two lane rolls.
Trig uses float32 Cody-Waite range reduction (4-part pi/2) + minimax polynomials; checked against
float64 over every position 0..131072 and all 32 frequencies (max abs error ~1e-7).
Rotation arithmetic is bf16 (product and sum each rounded to bf16, as in the contract).
"""
import math

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_j = np.arange(32, dtype=np.float32)
_p = np.float32(150000.0) ** (2 * _j / np.float32(64))
_corr = lambda n: 64 * math.log(4096 / (n * 2 * math.pi)) / (2 * math.log(150000.0))
_lo, _hi = max(_corr(32), 0), min(_corr(1), 63)
_ramp = np.clip((_j - np.float32(_lo)) / np.float32(_hi - _lo), 0, 1).astype(np.float32)
_INV_FREQ = ((1 - _ramp) / _p + _ramp / (32 * _p)).astype(np.float32)
_FREQ_TILE = np.tile(np.tile(_INV_FREQ, 4)[None, :], (8, 1)).astype(np.float32)  # [8, 128]
_AF = float(np.float32(1 + 0.1 * math.log(32)))


def _split(v, nbits, parts):
    out, rem = [], v
    for _ in range(parts - 1):
        m, e = math.frexp(float(np.float32(rem)))
        x = math.ldexp(math.floor(m * 2 ** nbits + 0.5) / 2 ** nbits, e)
        out.append(float(np.float32(x)))
        rem -= x
    out.append(float(np.float32(rem)))
    return out


_PIO2 = _split(math.pi / 2, 8, 4)
_TWO_OVER_PI = float(np.float32(2 / math.pi))

SUB = 32  # tokens per inner step


def _sincos(ph):
    k = jnp.floor(ph * _TWO_OVER_PI + 0.5)
    r = ph
    for c in _PIO2:
        r = r - k * c
    r2 = r * r
    s = ((-1.9515295891e-4 * r2 + 8.3321608736e-3) * r2 - 1.6666654611e-1) * r2 * r + r
    c = ((2.443315711809948e-5 * r2 - 1.388731625493765e-3) * r2 + 4.166664568298827e-2) * r2 * r2 \
        - 0.5 * r2 + 1.0
    q = k.astype(jnp.int32) & 3
    swap = (q & 1) == 1
    sv = jnp.where(swap, c, s)
    cv = jnp.where(swap, s, c)
    sin = jnp.where((q & 2) == 2, -sv, sv)
    cos = jnp.where(((q + 1) & 2) == 2, -cv, cv)
    return sin, cos


def _kernel(pos_ref, f_ref, q_ref, k_ref, qo_ref, ko_ref, *scratch):
    tb = q_ref.shape[0]
    if scratch:  # positions arrive lane-major [1, tb]: broadcast + transpose once per step -> [tb, 128]
        pos_scr, = scratch
        prow = pos_ref[...].astype(jnp.float32)
        pos_scr[...] = jnp.transpose(jnp.broadcast_to(prow, (128, tb)))
        pos_src = pos_scr
    else:
        pos_src = pos_ref
    sub = min(SUB, tb)
    nq = q_ref.shape[1] // 128
    nk = k_ref.shape[1] // 128
    freq = f_ref[0:1, :]
    lane_f = jax.lax.broadcasted_iota(jnp.int32, (sub, 128), 1)
    first_f = (lane_f & 63) < 32
    lane_u = jax.lax.broadcasted_iota(jnp.int32, (sub // 2, 128), 1)
    first_u = (lane_u & 63) < 32

    def body(i, carry):
        r0 = pl.multiple_of(i * sub, sub)
        pos = pos_src[pl.ds(r0, sub), :].astype(jnp.float32)  # [sub, 1] or [sub, 128]
        ph = pos * freq  # [sub, 128]
        sin, cos = _sincos(ph)
        c = (cos * _AF).astype(jnp.bfloat16)
        s32 = sin * _AF
        s = jnp.where(first_f, -s32, s32).astype(jnp.bfloat16)

        def rot(x):
            xu = pltpu.bitcast(x, jnp.uint32)
            a = pltpu.roll(xu, 96, 1)  # a[l] = x[l + 32]
            b = pltpu.roll(xu, 32, 1)  # b[l] = x[l - 32]
            r = pltpu.bitcast(jnp.where(first_u, a, b), jnp.bfloat16)
            return x * c + r * s

        for col in range(nq):
            sl = pl.ds(col * 128, 128)
            qo_ref[pl.ds(r0, sub), sl] = rot(q_ref[pl.ds(r0, sub), sl])
        for col in range(nk):
            sl = pl.ds(col * 128, 128)
            ko_ref[pl.ds(r0, sub), sl] = rot(k_ref[pl.ds(r0, sub), sl])
        return carry

    jax.lax.fori_loop(0, tb // sub, body, 0)


def _pick_block(t):
    for tb in (256, 128, 64, 32):
        if t % tb == 0 and t // tb >= 2:
            return tb
    return t


def run(q, k, positions):
    t, hq, d = q.shape
    hk = k.shape[1]
    tp = t
    pad = (-t) % 32
    q2 = q.reshape(t, hq * d)
    k2 = k.reshape(t, hk * d)
    pos2 = positions.astype(jnp.int32).reshape(1, t)
    if pad:
        tp = t + pad
        q2 = jnp.pad(q2, ((0, pad), (0, 0)))
        k2 = jnp.pad(k2, ((0, pad), (0, 0)))
        pos2 = jnp.pad(pos2, ((0, 0), (0, pad)))
    tb = _pick_block(tp)
    grid = (tp // tb,)
    if tb % 128 == 0:
        pos_spec = pl.BlockSpec((1, tb), lambda i: (0, i))
        scratch = [pltpu.VMEM((tb, 128), jnp.float32)]
    else:
        pos2 = pos2.reshape(tp, 1)
        pos_spec = pl.BlockSpec((tb, 1), lambda i: (i, 0))
        scratch = []
    kw = {}
    if jax.default_backend() != "tpu":
        kw["interpret"] = pltpu.InterpretParams()
    qo, ko = pl.pallas_call(
        _kernel,
        grid=grid,
        in_specs=[
            pos_spec,
            pl.BlockSpec((8, 128), lambda i: (0, 0)),
            pl.BlockSpec((tb, hq * d), lambda i: (i, 0)),
            pl.BlockSpec((tb, hk * d), lambda i: (i, 0)),
        ],
        out_specs=[
            pl.BlockSpec((tb, hq * d), lambda i: (i, 0)),
            pl.BlockSpec((tb, hk * d), lambda i: (i, 0)),
        ],
        out_shape=[
            jax.ShapeDtypeStruct((tp, hq * d), q.dtype),
            jax.ShapeDtypeStruct((tp, hk * d), k.dtype),
        ],
        scratch_shapes=scratch,
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",),
                                             vmem_limit_bytes=48 * 1024 * 1024),
        **kw,
    )(pos2, jnp.asarray(_FREQ_TILE), q2, k2)
    if pad:
        qo, ko = qo[:t], ko[:t]
    return qo.reshape(t, hq, d), ko.reshape(t, hk, d)

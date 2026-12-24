"""gpt-oss YaRN RoPE.

Large token counts (prefill): plain XLA fusion, already at the HBM roofline for the padded
[tokens, heads, 64] bf16 layouts.  Small token counts (decode): one Pallas kernel that computes
the phase, cos/sin (explicit Cody-Waite range reduction + polynomials, pure mul/add), and the
rotation of both q and k, so the whole op is a single TPU program instead of several fusions.
The half-swap x[..., 32:] | x[..., :32] is done exactly on the MXU with a 0/1 permutation matrix.
"""
import functools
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
_INV_FREQ_NP = ((1 - _ramp) / _p + _ramp / (32 * _p)).astype(np.float32)
INV_FREQ = jnp.asarray(_INV_FREQ_NP)
ATTENTION_FACTOR = np.float32(1 + 0.1 * math.log(32))

_INV64_NP = np.concatenate([_INV_FREQ_NP, _INV_FREQ_NP])[None, :].astype(np.float32)        # (1, 64)
_SIGN64_NP = np.concatenate([-np.ones(32), np.ones(32)])[None, :].astype(np.float32)         # (1, 64)
_SWAP_NP = np.zeros((64, 64), np.float32)
_SWAP_NP[(np.arange(64) + 32) % 64, np.arange(64)] = 1.0  # (x @ P)[:, j] = x[:, (j + 32) % 64]


def _round_bits(v, bits):
    e = math.floor(math.log2(abs(v)))
    scale = 2.0 ** (bits - 1 - e)
    return round(v * scale) / scale


_HALF_PI = math.pi / 2
_C1 = _round_bits(_HALF_PI, 7)
_C2 = _round_bits(_HALF_PI - _C1, 7)
_C3 = float(np.float32(_HALF_PI - _C1 - _C2))
_TWO_OVER_PI = float(np.float32(2 / math.pi))


def _sincos(x):
    """float32 sin/cos accurate to ~1e-7 absolute for |x| < 2**17, using only mul/add/floor/select."""
    f32 = jnp.float32
    kf = jnp.floor(x * f32(_TWO_OVER_PI) + f32(0.5))
    r = x - kf * f32(_C1)
    r = r - kf * f32(_C2)
    r = r - kf * f32(_C3)
    r2 = r * r
    s = r * (f32(1.0) + r2 * (f32(-1 / 6) + r2 * (f32(1 / 120) + r2 * (f32(-1 / 5040) + r2 * f32(1 / 362880)))))
    c = f32(1.0) + r2 * (f32(-0.5) + r2 * (f32(1 / 24) + r2 * (f32(-1 / 720) + r2 * (f32(1 / 40320)
                                                                                     + r2 * f32(-1 / 3628800)))))
    qf = kf - f32(4.0) * jnp.floor(kf * f32(0.25))  # k mod 4 in {0, 1, 2, 3}
    odd = (qf == f32(1.0)) | (qf == f32(3.0))
    sin_v = jnp.where(odd, c, s)
    cos_v = jnp.where(odd, s, c)
    sin_v = jnp.where(qf >= f32(2.0), -sin_v, sin_v)
    cos_v = jnp.where((qf == f32(1.0)) | (qf == f32(2.0)), -cos_v, cos_v)
    return sin_v, cos_v


def _bf16r(v):
    return v.astype(jnp.bfloat16).astype(jnp.float32)


def _kernel(pos_ref, inv_ref, sign_ref, swap_ref, q_ref, k_ref, qo_ref, ko_ref, ph_scr, c_scr, s_scr, *, tb):
    base = pl.program_id(0) * tb
    inv = inv_ref[...]  # (1, 64)
    for t in range(tb):
        pos_v = jnp.full((1, 64), pos_ref[base + t], jnp.int32).astype(jnp.float32)
        ph_scr[pl.ds(t, 1), :] = pos_v * inv
    sin_v, cos_v = _sincos(ph_scr[...])
    cos_t = _bf16r(cos_v * ATTENTION_FACTOR)
    sin_t = _bf16r(sin_v * ATTENTION_FACTOR) * sign_ref[...]  # [-sin | +sin]
    for t in range(tb):
        c_scr[t] = cos_t[t:t + 1, :]
        s_scr[t] = sin_t[t:t + 1, :]
    c3 = c_scr[...]  # (tb, 1, 64)
    s3 = s_scr[...]
    swap = swap_ref[...]  # (64, 64) bf16

    def rotate(x_ref, o_ref):
        x = x_ref[...]
        n, h, d = x.shape
        xf = x.astype(jnp.float32)
        x2 = xf.reshape(n * h, d).astype(jnp.bfloat16)
        xs = jnp.dot(x2, swap, preferred_element_type=jnp.float32).reshape(n, h, d)
        o_ref[...] = (_bf16r(xf * c3) + _bf16r(xs * s3)).astype(o_ref.dtype)

    rotate(q_ref, qo_ref)
    rotate(k_ref, ko_ref)


def _pallas_rope(q, k, positions, tb):
    t, hq, d = q.shape
    hk = k.shape[1]
    interpret = pltpu.InterpretParams() if jax.default_backend() != "tpu" else False
    inv64 = jnp.asarray(_INV64_NP)
    sign64 = jnp.asarray(_SIGN64_NP)
    swap = jnp.asarray(_SWAP_NP, jnp.bfloat16)
    full2 = lambda i: (0, 0)
    return pl.pallas_call(
        functools.partial(_kernel, tb=tb),
        grid=(t // tb,),
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.SMEM),
            pl.BlockSpec((1, 64), full2),
            pl.BlockSpec((1, 64), full2),
            pl.BlockSpec((64, 64), full2),
            pl.BlockSpec((tb, hq, d), lambda i: (i, 0, 0)),
            pl.BlockSpec((tb, hk, d), lambda i: (i, 0, 0)),
        ],
        out_specs=[
            pl.BlockSpec((tb, hq, d), lambda i: (i, 0, 0)),
            pl.BlockSpec((tb, hk, d), lambda i: (i, 0, 0)),
        ],
        out_shape=[jax.ShapeDtypeStruct(q.shape, q.dtype), jax.ShapeDtypeStruct(k.shape, k.dtype)],
        scratch_shapes=[
            pltpu.VMEM((max(8, -(-tb // 8) * 8), 64), jnp.float32),
            pltpu.VMEM((tb, 1, 64), jnp.float32),
            pltpu.VMEM((tb, 1, 64), jnp.float32),
        ],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",)),
        interpret=interpret,
    )(positions, inv64, sign64, swap, q, k)


def _xla_rope(q, k, positions):
    phase = positions.astype(jnp.float32)[:, None] * INV_FREQ[None, :]
    cos = (jnp.cos(phase) * ATTENTION_FACTOR).astype(jnp.bfloat16)[:, None, :]
    sin = (jnp.sin(phase) * ATTENTION_FACTOR).astype(jnp.bfloat16)[:, None, :]

    def rotate(x):
        first, second = x[..., :32], x[..., 32:]
        return jnp.concatenate((first * cos - second * sin,
                                second * cos + first * sin), axis=-1).astype(jnp.bfloat16)

    return rotate(q), rotate(k)


def _pick_tb(t):
    if t <= 64:
        return t
    if t <= 1024 and t % 32 == 0:
        return 32
    return None


def run(q, k, positions):
    t = q.shape[0]
    tb = _pick_tb(t)
    if tb is None or q.shape[-1] != 64 or k.shape[-1] != 64:
        return _xla_rope(q, k, positions)
    if t == 64:
        tb = 32
    qo, ko = _pallas_rope(q, k, positions.astype(jnp.int32), tb)
    return qo, ko

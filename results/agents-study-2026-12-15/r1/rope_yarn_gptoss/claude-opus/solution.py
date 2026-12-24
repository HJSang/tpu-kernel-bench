"""gpt-oss YaRN RoPE.

Large token counts (prefill): plain XLA fusion (same program as the baseline; it is HBM-bound).
Small token counts (decode / odd): one fused Pallas kernel (trig + Q and K rotation), replacing the
baseline's several small XLA launches.
"""
import math

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

j = np.arange(32, dtype=np.float32)
p = np.float32(150000.0) ** (2 * j / np.float32(64))
correction = lambda n: 64 * math.log(4096 / (n * 2 * math.pi)) / (2 * math.log(150000.0))
lo, hi = max(correction(32), 0), min(correction(1), 63)
ramp = np.clip((j - np.float32(lo)) / np.float32(hi - lo), 0, 1).astype(np.float32)
INV_FREQ_NP = ((1 - ramp) / p + ramp / (32 * p)).astype(np.float32)
INV_FREQ = jnp.asarray(INV_FREQ_NP)
ATTENTION_FACTOR = np.float32(1 + 0.1 * math.log(32))

# Lane l of a 64-wide head uses frequency l % 32.
INV_FREQ64 = np.concatenate([INV_FREQ_NP, INV_FREQ_NP]).reshape(1, 1, 64)
# Signed half-swap: (x @ PERM)[l] = -x[l+32] for l < 32, +x[l-32] for l >= 32.  Exact on the MXU.
_perm = np.zeros((64, 64), np.float32)
for _l in range(32):
    _perm[_l + 32, _l] = -1.0
    _perm[_l, _l + 32] = 1.0
PERM = _perm


def _split(v, bits):
    m, e = math.frexp(v)
    return math.ldexp(round(m * 2 ** bits), e - bits)


_PIO2 = math.pi / 2
_C1 = _split(_PIO2, 7)
_C2 = _split(_PIO2 - _C1, 7)
_C3 = float(np.float32(_PIO2 - _C1 - _C2))
_TWO_OVER_PI = float(np.float32(2 / math.pi))


def _sincos(x):
    """float32 sin/cos with Cody-Waite reduction (exact for |x| < 2**17 multiples) + Cephes polys."""
    k = jnp.floor(x * np.float32(_TWO_OVER_PI) + np.float32(0.5))
    r = x - k * np.float32(_C1)
    r = r - k * np.float32(_C2)
    r = r - k * np.float32(_C3)
    z = r * r
    s = ((np.float32(-1.9515295891e-4) * z + np.float32(8.3321608736e-3)) * z
         - np.float32(1.6666654611e-1)) * z * r + r
    c = ((np.float32(2.443315711809948e-5) * z - np.float32(1.388731625493765e-3)) * z
         + np.float32(4.166664568298827e-2)) * z * z - np.float32(0.5) * z + np.float32(1.0)
    q = k.astype(jnp.int32)
    swap = (q & 1) == 1
    sv = jnp.where(swap, c, s)
    cv = jnp.where(swap, s, c)
    sv = jnp.where((q & 2) != 0, -sv, sv)
    cv = jnp.where(((q + 1) & 2) != 0, -cv, cv)
    return sv, cv


def _kernel(pos_ref, invf_ref, perm_ref, q_ref, k_ref, qo_ref, ko_ref):
    t = q_ref.shape[0]
    pos = jnp.concatenate([jnp.full((1, 1, 64), pos_ref[i], jnp.int32) for i in range(t)], axis=0)
    phase = pos.astype(jnp.float32) * invf_ref[...]          # [t, 1, 64] f32
    s, c = _sincos(phase)
    cos = (c * ATTENTION_FACTOR).astype(jnp.bfloat16).astype(jnp.float32)
    sin = (s * ATTENTION_FACTOR).astype(jnp.bfloat16).astype(jnp.float32)
    perm = perm_ref[...]

    def rotate(x_ref, o_ref):
        n, h, d = x_ref.shape
        xf = x_ref[...].astype(jnp.float32)
        x2 = xf.reshape(n * h, d).astype(jnp.bfloat16)
        xp = jnp.dot(x2, perm, preferred_element_type=jnp.float32).reshape(n, h, d)
        bf = lambda v: v.astype(jnp.bfloat16).astype(jnp.float32)
        o_ref[...] = (bf(xf * cos) + bf(xp * sin)).astype(o_ref.dtype)

    rotate(q_ref, qo_ref)
    rotate(k_ref, ko_ref)


def _fused_small(q, k, positions):
    t = q.shape[0]
    interpret = pltpu.InterpretParams() if jax.default_backend() != "tpu" else False
    vmem = pltpu.VMEM
    full = lambda shape: pl.BlockSpec(shape, lambda: (0,) * len(shape), memory_space=vmem)
    return pl.pallas_call(
        _kernel,
        out_shape=(jax.ShapeDtypeStruct(q.shape, q.dtype), jax.ShapeDtypeStruct(k.shape, k.dtype)),
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.SMEM),
            full((1, 1, 64)),
            full((64, 64)),
            full(q.shape),
            full(k.shape),
        ],
        out_specs=(full(q.shape), full(k.shape)),
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=48 * 1024 * 1024),
        interpret=interpret,
    )(positions, jnp.asarray(INV_FREQ64), jnp.asarray(PERM, jnp.bfloat16), q, k)


def _xla(q, k, positions):
    phase = positions.astype(jnp.float32)[:, None] * INV_FREQ[None, :]
    cos = (jnp.cos(phase) * ATTENTION_FACTOR).astype(jnp.bfloat16)[:, None, :]
    sin = (jnp.sin(phase) * ATTENTION_FACTOR).astype(jnp.bfloat16)[:, None, :]

    def rotate(x):
        first, second = x[..., :32], x[..., 32:]
        return jnp.concatenate((first * cos - second * sin,
                                second * cos + first * sin), axis=-1).astype(jnp.bfloat16)

    return rotate(q), rotate(k)


def run(q, k, positions):
    if q.shape[0] <= 128:
        return _fused_small(q, k, positions)
    return _xla(q, k, positions)

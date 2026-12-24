"""gpt-oss YaRN RoPE as one fused Pallas TPU kernel.

One pallas_call does everything for q and k: the float32 phase/trig, the bf16 cos/sin,
and the split-half rotation, over token blocks that the compiler double buffers and
pipelines.  The grid is chosen from the token count alone.
"""
import math

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

# --- YaRN constants (float32 inv_freq, unrounded ramp) -----------------------------------
_j = np.arange(32, dtype=np.float32)
_p = np.float32(150000.0) ** (2 * _j / np.float32(64))


def _correction(n):
    return 64 * math.log(4096 / (n * 2 * math.pi)) / (2 * math.log(150000.0))


_lo = max(_correction(32), 0)
_hi = min(_correction(1), 63)
_ramp = np.clip((_j - np.float32(_lo)) / np.float32(_hi - _lo), 0, 1).astype(np.float32)
INV_FREQ = jnp.asarray(((1 - _ramp) / _p + _ramp / (32 * _p)).astype(np.float32))
AF = np.float32(1 + 0.1 * math.log(32))

_HALF = 32
_BIG = 128          # token block for the long (prefill) workloads
_SMALL = 256        # largest token count handled as a single block
_BUF = pl.Buffered(2)


def _kernel(q_ref, k_ref, pos_ref, inv_ref, qo_ref, ko_ref):
    inv = inv_ref[...]
    phase = pos_ref[...].astype(jnp.float32)[:, None] * inv[None, :]
    cos = (jnp.cos(phase) * AF).astype(jnp.bfloat16)
    sin = (jnp.sin(phase) * AF).astype(jnp.bfloat16)
    # 64-wide coefficients: cos is repeated, the sine sign flips on the low half.
    cw = jnp.concatenate([cos, cos], axis=-1)[:, None, :]
    sw = jnp.concatenate([-sin, sin], axis=-1)[:, None, :]
    x = q_ref[...]
    qo_ref[...] = x * cw + jnp.concatenate([x[..., _HALF:], x[..., :_HALF]], axis=-1) * sw
    y = k_ref[...]
    ko_ref[...] = y * cw + jnp.concatenate([y[..., _HALF:], y[..., :_HALF]], axis=-1) * sw


def _rot_spec(b, shape):
    return pl.BlockSpec(shape, lambda i: (i, 0, 0), pipeline_mode=_BUF)


def _block(tok):
    """Token block size that satisfies the Pallas TPU block-shape rules, or None.

    positions is rank 1, so its block must be the whole array, a multiple of 1024, or a
    power of two >= 128: hence one block for short sequences and _BIG otherwise.
    """
    if tok <= _SMALL:
        return tok                      # block == array dim
    if tok % _BIG == 0:
        return _BIG
    return None


def _pallas_run(q, k, positions, b):
    tok = q.shape[0]
    kw = dict(
        out_shape=[jax.ShapeDtypeStruct(q.shape, q.dtype),
                   jax.ShapeDtypeStruct(k.shape, k.dtype)],
        grid=(tok // b,),
        in_specs=[_rot_spec(b, (b, 64, 64)), _rot_spec(b, (b, 8, 64)),
                  pl.BlockSpec((b,), lambda i: (i,), pipeline_mode=_BUF),
                  pl.BlockSpec((_HALF,), lambda i: (0,))],
        out_specs=[_rot_spec(b, (b, 64, 64)), _rot_spec(b, (b, 8, 64))],
    )
    if jax.default_backend() != "tpu":
        kw["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(_kernel, **kw)(q, k, positions, INV_FREQ)


def _jax_run(q, k, positions):
    """The reference-shaped plain JAX path, used for token counts the kernel cannot tile."""
    phase = positions.astype(jnp.float32)[:, None] * INV_FREQ[None, :]
    cos = (jnp.cos(phase) * AF).astype(jnp.bfloat16)[:, None, :]
    sin = (jnp.sin(phase) * AF).astype(jnp.bfloat16)[:, None, :]

    def rotate(x):
        first, second = x[..., :_HALF], x[..., _HALF:]
        return jnp.concatenate((first * cos - second * sin,
                                second * cos + first * sin), axis=-1).astype(jnp.bfloat16)

    return rotate(q), rotate(k)


def run(q, k, positions):
    b = _block(q.shape[0])
    if b is None:
        return _jax_run(q, k, positions)
    return _pallas_run(q, k, positions, b)

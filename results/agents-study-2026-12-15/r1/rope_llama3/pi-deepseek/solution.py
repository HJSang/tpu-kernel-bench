"""Llama-3.1 RoPE (full-width, split-half).

Two paths, chosen from the static token count:

* large token counts: one Pallas TPU kernel that loads a block of q and k, computes the
  64 inverse frequencies for the block's tokens once (float32 cos/sin, cast to bf16),
  and applies the rotation, streaming each element exactly once through HBM;
* small token counts: the plain-JAX formulation (already launch-bound on the device, so
  it is kept bit-identical to the shipped baseline).
"""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

# The 64 base inverse frequencies, as float32 bit patterns (the contract's math, evaluated
# once here in float32 so that no pow/divide is replayed at run time).
_INV = jnp.asarray([
    1.0, 0.8146172165870667, 0.6636012196540833, 0.5405809879302979,
    0.44036662578582764, 0.3587302267551422, 0.2922278046607971,
    0.2380538433790207, 0.193922758102417, 0.1579728126525879,
    0.12868738174438477, 0.10483095049858093, 0.08539710193872452,
    0.06956595182418823, 0.05666961893439293, 0.046164046972990036,
    0.03760603070259094, 0.030634520575404167, 0.02495540864765644,
    0.020329104736447334, 0.016560440883040428, 0.013490420766174793,
    0.010989529080688953, 0.008952259086072445, 0.00729266507551074,
    0.0059407297521829605, 0.00483942124992609, 0.003942275885492563,
    0.0032114461064338684, 0.0021665706299245358, 0.0013718936825171113,
    0.0008567514596506953, 0.0005248460220173001, 0.0003126936499029398,
    0.0001785077911335975, 9.556212899042293e-05, 7.784655463183299e-05,
    6.341514381347224e-05, 5.1659073506016284e-05, 4.208236714475788e-05,
    3.428102354519069e-05, 2.7925909307668917e-05, 2.274892722198274e-05,
    1.8531669411459006e-05, 1.5096217794052791e-05, 1.2297638932068367e-05,
    1.0017867680289783e-05, 8.160727702488657e-06, 6.647870577580761e-06,
    5.415469331637723e-06, 4.411534519022098e-06, 3.593712335714372e-06,
    2.927499735960737e-06, 2.3847917418606812e-06, 1.9426925064180978e-06,
    1.5825507944100536e-06, 1.289173155782919e-06, 1.050182618200779e-06,
    8.554969213037111e-07, 6.969025321268418e-07, 5.677088097399974e-07,
    4.6246537976912805e-07, 3.767322880321444e-07, 3.068925877869333e-07,
], jnp.float32)

_BT = 128  # tokens per kernel block
_HALF = 64


def _rotate(x, cos, sin):
    """cos/sin are [tokens, 64] bf16; x is [tokens, heads, 128]."""
    x = x.astype(jnp.bfloat16)
    lo, hi = x[:, :, :_HALF], x[:, :, _HALF:]
    c = cos[:, None, :]
    s = sin[:, None, :]
    return jnp.concatenate([lo * c - hi * s, hi * c + lo * s], axis=-1)


def _kernel():
    def kernel(pos_ref, inv_ref, q_ref, k_ref, qo_ref, ko_ref):
        angles = pos_ref[...].astype(jnp.float32)[:, None] * inv_ref[...][None, :]
        cos = jnp.cos(angles).astype(jnp.bfloat16)
        sin = jnp.sin(angles).astype(jnp.bfloat16)
        qo_ref[...] = _rotate(q_ref[...], cos, sin)
        ko_ref[...] = _rotate(k_ref[...], cos, sin)

    return kernel


def _pallas_rope(q, k, positions):
    tokens, hq = q.shape[0], q.shape[1]
    hk = k.shape[1]
    bt = _BT
    grid = (tokens // bt,)
    bufd = pl.Buffered(buffer_count=2)
    q_spec = pl.BlockSpec((bt, hq, _HALF * 2), lambda i: (i, 0, 0), pipeline_mode=bufd)
    k_spec = pl.BlockSpec((bt, hk, _HALF * 2), lambda i: (i, 0, 0), pipeline_mode=bufd)
    pos_spec = pl.BlockSpec((bt,), lambda i: (i,), pipeline_mode=bufd)
    if jax.default_backend() != "tpu":
        kw = {"interpret": pltpu.InterpretParams()}
    else:
        kw = {}
    return pl.pallas_call(
        _kernel(),
        grid=grid,
        in_specs=[pos_spec, pl.BlockSpec((_HALF,), lambda i: (0,)), q_spec, k_spec],
        out_specs=[q_spec, k_spec],
        out_shape=[jax.ShapeDtypeStruct(q.shape, q.dtype),
                   jax.ShapeDtypeStruct(k.shape, k.dtype)],
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=64 * 1024 * 1024),
        **kw,
    )(positions, _INV, q, k)


def _plain_rope(q, k, positions):
    freqs = positions.astype(jnp.float32)[:, None] * _INV[None, :]
    angles = jnp.concatenate((freqs, freqs), axis=-1)
    cos = jnp.cos(angles).astype(jnp.bfloat16)[:, None, :]
    sin = jnp.sin(angles).astype(jnp.bfloat16)[:, None, :]

    def rotate(x):
        half = x.shape[-1] // 2
        rotated = jnp.concatenate((-x[..., half:], x[..., :half]), axis=-1)
        return (x * cos + rotated * sin).astype(jnp.bfloat16)

    return rotate(q), rotate(k)


def run(q, k, positions):
    tokens = q.shape[0]
    if tokens >= 256 and tokens % _BT == 0:
        return _pallas_rope(q, k, positions)
    return _plain_rope(q, k, positions)

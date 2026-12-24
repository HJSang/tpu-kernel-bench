"""DeepSeek-V3 interleaved YaRN RoPE.

Prefill path: one fused Pallas TPU kernel that DMAs (tokens, 128, 64) bf16 blocks, builds the
YaRN angles from the int32 positions inside the kernel (bf16 cos/sin, exactly as the reference),
rotates the even/odd interleaved pairs and stores the concatenated rotated halves.  One read and
one write of q_pe, no intermediates.

Small shapes (decode) keep the plain-JAX formulation, which is already a single small fusion.
"""
import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

THETA = 10000.0
FACTOR = 40.0
ORIGINAL_CONTEXT = 4096.0


# ---------------------------------------------------------------- YaRN frequencies
def _inv_freq(dim):
    """float32 inverse frequencies, computed in float64 like the reference oracle."""
    j = np.arange(dim // 2, dtype=np.float32)
    pos_freqs = np.power(np.float32(THETA), 2.0 * j / np.float32(dim)).astype(np.float32)
    corr_fast = 64.0 * np.log(ORIGINAL_CONTEXT / (32.0 * 2.0 * np.pi)) / (2.0 * np.log(THETA))
    corr_slow = 64.0 * np.log(ORIGINAL_CONTEXT / (1.0 * 2.0 * np.pi)) / (2.0 * np.log(THETA))
    low = max(float(np.floor(corr_fast)), 0.0)
    high = min(float(np.ceil(corr_slow)), dim - 1.0)
    ramp = np.clip((j - np.float32(low)) / np.float32(high - low), 0.0, 1.0).astype(np.float32)
    interp = (1.0 / (np.float32(FACTOR) * pos_freqs)).astype(np.float32)
    extrap = (1.0 / pos_freqs).astype(np.float32)
    return (interp * ramp + extrap * (1.0 - ramp)).astype(np.float32)


INV64 = _inv_freq(64)
TOK_BLK = 128  # tokens per program: positions blocks must be a power of two >= 128


# ---------------------------------------------------------------- plain JAX path
def _correction(rotations):
    return 64.0 * jnp.log(ORIGINAL_CONTEXT / (rotations * 2.0 * jnp.pi)) / (2.0 * jnp.log(THETA))


def _rotate(x, cos, sin):
    a, b = x[..., 0::2], x[..., 1::2]
    return jnp.concatenate([a * cos - b * sin, b * cos + a * sin], axis=-1)


def _plain(q_pe, k_pe, positions):
    dim = q_pe.shape[-1]
    j = jnp.arange(dim // 2, dtype=jnp.float32)
    pos_freqs = THETA ** (2.0 * j / dim)
    low = jnp.maximum(jnp.floor(_correction(32.0)), 0.0)
    high = jnp.minimum(jnp.ceil(_correction(1.0)), dim - 1.0)
    ramp = jnp.clip((j - low) / (high - low), 0.0, 1.0)
    inv = (1.0 / (FACTOR * pos_freqs)) * ramp + (1.0 / pos_freqs) * (1.0 - ramp)
    angle = positions.astype(jnp.float32)[:, None] * inv[None, :]
    cos = jnp.cos(angle).astype(jnp.bfloat16)
    sin = jnp.sin(angle).astype(jnp.bfloat16)
    return _rotate(q_pe, cos[:, None, :], sin[:, None, :]), _rotate(k_pe, cos, sin)


# ---------------------------------------------------------------- fused Pallas kernel
def _rope_kernel(dim, heads):
    tok_blk = TOK_BLK
    half = dim // 2

    def kernel(q_ref, k_ref, pos_ref, inv_ref, qo_ref, ko_ref):
        inv = inv_ref[...]
        angle = pos_ref[...].astype(jnp.float32)[:, None] * inv[None, :]  # (T, half) f32
        cos = jnp.cos(angle).astype(jnp.bfloat16)
        sin = jnp.sin(angle).astype(jnp.bfloat16)
        # queries: one shared angle per token, broadcast over the 128 heads
        q = jnp.reshape(q_ref[...], (tok_blk, heads, half, 2))
        qa = q[..., 0]
        qb = q[..., 1]
        c3 = cos[:, None, :]
        s3 = sin[:, None, :]
        qo_ref[...] = jnp.concatenate([qa * c3 - qb * s3, qb * c3 + qa * s3], axis=-1)
        # shared key
        k = jnp.reshape(k_ref[...], (tok_blk, half, 2))
        ka = k[..., 0]
        kb = k[..., 1]
        ko_ref[...] = jnp.concatenate([ka * cos - kb * sin, kb * cos + ka * sin], axis=-1)

    return kernel


def _rope_pallas(q_pe, k_pe, positions):
    tok, heads, dim = q_pe.shape
    tok_blk = TOK_BLK
    kernel = _rope_kernel(dim, heads)
    qspec = pl.BlockSpec((tok_blk, heads, dim), lambda i: (i, 0, 0))
    kspec = pl.BlockSpec((tok_blk, dim), lambda i: (i, 0))
    pspec = pl.BlockSpec((tok_blk,), lambda i: (i,))
    inv = jnp.asarray(INV64) if dim == 64 else jnp.asarray(_inv_freq(dim))
    ispec = pl.BlockSpec((dim // 2,), lambda i: (0,))
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        kernel,
        grid=(tok // tok_blk,),
        in_specs=[qspec, kspec, pspec, ispec],
        out_specs=[qspec, kspec],
        out_shape=[jax.ShapeDtypeStruct((tok, heads, dim), jnp.bfloat16),
                   jax.ShapeDtypeStruct((tok, dim), jnp.bfloat16)],
        **kwargs,
    )(q_pe, k_pe, positions, inv)


def run(q_pe, k_pe, positions):
    tok = q_pe.shape[0]
    if tok % TOK_BLK == 0 and tok >= 1024:
        return _rope_pallas(q_pe, k_pe, positions)
    return _plain(q_pe, k_pe, positions)

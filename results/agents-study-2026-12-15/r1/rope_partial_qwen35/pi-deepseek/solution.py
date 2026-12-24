"""Qwen3.5 text-only partial RoPE, fast path: one streamed Pallas kernel for prefill.

Channel layout of one token/head row (256 channels): the rotary part is channels 0..63
with pairs (f, f+32), channels 64..255 pass through.  Pairs are a *fixed lane distance*
apart, so with ``rot_a[c] = x[c+32]`` and ``rot_b[c] = x[c-32]`` (lane rotates of the full
256-wide row, no wasted lanes and perfectly contiguous HBM blocks):

    out = x*C + rot_a*S1 + rot_b*S2
    C  = [cos, cos, 1, 1, ...]           (256)
    S1 = [-sin, 0, 0, ...]               (only lanes 0..31, paired with lanes 32..63)
    S2 = [0, +sin, 0, ...]               (only lanes 32..63, paired with lanes 0..31)

For the pass-through lanes S1 = S2 = 0, so the extra terms are exact zeros and the result
is bitwise the same bf16 arithmetic the reference performs (per-product bf16 rounding).
"""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

THETA = 10000000.0
ROTARY_DIM = 64
F32 = jnp.float32
BF16 = jnp.bfloat16

TOKENS_PER_BLOCK = 8
HALF = 32


def _tables(positions):
  """Per-token bf16 coefficient rows of width 256 (f32 angles, as in the reference)."""
  idx = jnp.arange(0, ROTARY_DIM, 2, dtype=F32)
  inv_freq = F32(1.0) / (F32(THETA) ** (idx / F32(ROTARY_DIM)))
  angles = positions.astype(F32)[:, None] * inv_freq[None, :]      # (T, 32)
  cos = jnp.cos(angles).astype(BF16)
  sin = jnp.sin(angles).astype(BF16)
  pad = jnp.zeros((positions.shape[0], 256 - ROTARY_DIM), BF16)
  ones = jnp.ones((positions.shape[0], 256 - ROTARY_DIM), BF16)
  c = jnp.concatenate([cos, cos, ones], axis=-1)                   # (T, 256)
  s1 = jnp.concatenate([-sin, pad[:, :HALF], pad], axis=-1)
  s2 = jnp.concatenate([pad[:, :HALF], sin, pad], axis=-1)
  return c[:, None, :], s1[:, None, :], s2[:, None, :]


def _kernel(c_ref, s1_ref, s2_ref, q_ref, k_ref, qo_ref, ko_ref):
  c = c_ref[...]                                       # (nt, 1, 256)
  s1 = s1_ref[...]
  s2 = s2_ref[...]
  x = q_ref[...]                                       # (nt, 24, 256)
  qo_ref[...] = x * c + pltpu.roll(x, 256 - HALF, axis=2) * s1 \
      + pltpu.roll(x, HALF, axis=2) * s2
  y = k_ref[...]                                       # (nt, 4, 256)
  ko_ref[...] = y * c + pltpu.roll(y, 256 - HALF, axis=2) * s1 \
      + pltpu.roll(y, HALF, axis=2) * s2


def _rope_pallas(q, k, positions):
  tokens = q.shape[0]
  nt = TOKENS_PER_BLOCK
  nprog = tokens // nt
  c, s1, s2 = _tables(positions)
  index_map = lambda i: (i, 0, 0)                      # Blocked -> block index
  spec_c = pl.BlockSpec((nt, 1, 256), index_map, pipeline_mode=pl.Buffered(2))
  spec_q = pl.BlockSpec((nt, 24, 256), index_map, pipeline_mode=pl.Buffered(2))
  spec_k = pl.BlockSpec((nt, 4, 256), index_map, pipeline_mode=pl.Buffered(2))
  out_shape = [jax.ShapeDtypeStruct((tokens, 24, 256), BF16),
               jax.ShapeDtypeStruct((tokens, 4, 256), BF16)]
  interpret = None if jax.default_backend() == "tpu" else pltpu.InterpretParams()
  return pl.pallas_call(
      _kernel,
      out_shape=out_shape,
      grid=(nprog,),
      in_specs=[spec_c, spec_c, spec_c, spec_q, spec_k],
      out_specs=[spec_q, spec_k],
      name="qwen35_partial_rope",
      interpret=interpret,
  )(c, s1, s2, q, k)


def _rope_jax(x, positions):
  """Reference-shaped plain JAX path (small workloads)."""
  idx = jnp.arange(0, ROTARY_DIM, 2, dtype=F32)
  inv_freq = F32(1.0) / (F32(THETA) ** (idx / F32(ROTARY_DIM)))
  angles = positions.astype(F32)[:, None, None] * inv_freq[None, None, :]
  cos, sin = jnp.cos(angles).astype(BF16), jnp.sin(angles).astype(BF16)
  x1, x2 = x[..., :HALF], x[..., HALF:ROTARY_DIM]
  first = (x1 * cos).astype(BF16) - (x2 * sin).astype(BF16)
  second = (x2 * cos).astype(BF16) + (x1 * sin).astype(BF16)
  return jnp.concatenate(
      [first.astype(BF16), second.astype(BF16), x[..., ROTARY_DIM:]], axis=-1)


def run(q, k, positions):
  tokens = q.shape[0]
  if tokens % TOKENS_PER_BLOCK == 0 and tokens >= 512:
    return _rope_pallas(q, k, positions)
  return _rope_jax(q, positions), _rope_jax(k, positions)

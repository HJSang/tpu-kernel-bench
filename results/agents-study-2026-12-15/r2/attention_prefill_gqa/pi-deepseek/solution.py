"""Causal GQA prefill attention as a Pallas TPU flash-attention kernel.

Structure
---------
One program per `(batch, query head, query block)` for each KV block of the
prefix; the KV-block grid dimension is innermost, so Pallas pipelines the K/V
DMA across programs while the running softmax state (`m`, `l`, `acc`) stays in
VMEM and is carried along the sequential grid sweep (the same idiom the TPU
splash/flash kernels use).  Blocks past the diagonal are skipped entirely and
the causal mask is materialised only for the on-diagonal block.

Inside a program the KV block is walked in 128-key sub-tiles, i.e. exactly one
vector lane group, so the row statistics are `[bq, 128]` tiles that broadcast
against the scores with no `tile`/broadcast copies.

`heads * head_dim` is flattened into the last axis of q/k/v (a free reshape), so
a tile is `[token, head_dim]` selected by the block spec's last-axis block
index: no transposes, no repacking, and K/V are shared by the query heads of a
group straight from HBM.

Numerics: scores are produced directly in the log2 domain by folding
`128 ** -0.5 * log2(e)` into q (a single bf16 multiply of the q tile), the
softmax runs in fp32 with `exp2`, `p` is rounded to bf16 before the `p @ v`
MXU product with fp32 accumulation, and the final division by `l` happens once
per output tile.
"""
import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

SCALE = 128.0 ** -0.5
LOG2E = 1.4426950408889634
QSCALE = SCALE * LOG2E            # folded into q: scores come out in log2 units
MASK_VALUE = -0.7 * float(jnp.finfo(jnp.float32).max)
BK = 128                          # kv sub-tile == one vector lane group
DOT_B = (((1,), (1,)), ((), ()))


def _kernel(q_ref, k_ref, v_ref, o_ref, m_ref, l_ref, acc_ref, *, qscale, bq, bkv):
  i = pl.program_id(2)
  j = pl.program_id(3)

  @pl.when(j == 0)
  def _init():
    m_ref[...] = jnp.full(m_ref.shape, MASK_VALUE, jnp.float32)
    l_ref[...] = jnp.zeros(l_ref.shape, jnp.float32)
    acc_ref[...] = jnp.zeros(acc_ref.shape, jnp.float32)

  def _block(masked):
    # `q` carries the 1/sqrt(d) * log2(e) factor, so `q @ k.T` is the scaled
    # score already expressed in the log2 domain for a hardware exp2.
    q = q_ref[0] * qscale                                 # [bq, D] bf16
    for c in range(bkv // BK):
      k = k_ref[0, pl.dslice(c * BK, BK), :]              # [BK, D] bf16
      s = lax.dot_general(q, k, DOT_B, preferred_element_type=jnp.float32)
      if masked:
        row = lax.broadcasted_iota(jnp.int32, (bq, BK), 0) + i * bq
        col = lax.broadcasted_iota(jnp.int32, (bq, BK), 1) + (j * bkv + c * BK)
        s = jnp.where(col <= row, s, MASK_VALUE)

      m_prev = m_ref[...]                                 # [bq, BK] f32
      m_next = jnp.maximum(m_prev, jnp.max(s, axis=-1)[:, None])
      p = jnp.exp2(s - m_next)
      alpha = jnp.exp2(m_prev - m_next)
      m_ref[...] = m_next
      l_ref[...] = jnp.sum(p, axis=-1)[:, None] + alpha * l_ref[...]

      v = v_ref[0, pl.dslice(c * BK, BK), :]              # [BK, D] bf16
      o_curr = lax.dot(
          p.astype(jnp.bfloat16), v, preferred_element_type=jnp.float32)
      acc_ref[...] = acc_ref[...] * alpha + o_curr

  @pl.when(j < i)
  def _full():
    _block(False)

  @pl.when(j == i)
  def _diag():
    _block(True)
    l = l_ref[...]
    l_inv = 1.0 / jnp.where(l == 0.0, 1.0, l)
    o_ref[0] = (acc_ref[...] * l_inv).astype(o_ref.dtype)


def _attn_pallas(q, k, v, bq):
  batch, tokens, heads, dim = q.shape
  kv_heads = k.shape[2]
  groups = heads // kv_heads
  bkv = bq
  nblk = tokens // bq
  q2 = q.reshape(batch, tokens, heads * dim)
  k2 = k.reshape(batch, tokens, kv_heads * dim)
  v2 = v.reshape(batch, tokens, kv_heads * dim)

  # Int block dims are `Blocked`, so index maps return block indices.
  def q_map(b, h, i, j):
    del j
    return (b, i, h)

  def kv_map(b, h, i, j):
    return (b, lax.select(j <= i, j, 0), h // groups)

  def o_map(b, h, i, j):
    del j
    return (b, i, h)

  kv_spec = pl.BlockSpec((1, bkv, dim), kv_map)
  kwargs = {}
  if jax.default_backend() != "tpu":
    kwargs["interpret"] = pltpu.InterpretParams()

  return pl.pallas_call(
      functools.partial(_kernel, qscale=QSCALE, bq=bq, bkv=bkv),
      grid=(batch, heads, nblk, nblk),
      in_specs=[pl.BlockSpec((1, bq, dim), q_map), kv_spec, kv_spec],
      out_specs=pl.BlockSpec((1, bq, dim), o_map),
      scratch_shapes=[
          pltpu.VMEM((bq, BK), jnp.float32),      # m
          pltpu.VMEM((bq, BK), jnp.float32),      # l
          pltpu.VMEM((bq, dim), jnp.float32),     # acc
      ],
      out_shape=jax.ShapeDtypeStruct(q2.shape, q2.dtype),
      **kwargs,
  )(q2, k2, v2).reshape(q.shape)


def _attn_dense(q, k, v):
  """Fallback for shapes the tiled kernel does not cover (odd lengths)."""
  tokens = q.shape[1]
  groups = q.shape[2] // k.shape[2]
  qt = jnp.transpose(q, (0, 2, 1, 3))
  kt = jnp.transpose(k, (0, 2, 1, 3))
  vt = jnp.transpose(v, (0, 2, 1, 3))
  if groups > 1:
    kt = jnp.repeat(kt, groups, axis=1)
    vt = jnp.repeat(vt, groups, axis=1)
  s = jnp.einsum("bhtd,bhsd->bhts", qt, kt, preferred_element_type=jnp.float32)
  s = s.astype(jnp.bfloat16) * SCALE
  allowed = jnp.arange(tokens)[None, :] <= jnp.arange(tokens)[:, None]
  s = jnp.where(allowed, s, jnp.finfo(jnp.bfloat16).min).astype(jnp.float32)
  p = jax.nn.softmax(s, axis=-1).astype(jnp.bfloat16)
  o = jnp.einsum("bhts,bhsd->bhtd", p, vt, preferred_element_type=jnp.float32)
  return jnp.transpose(o.astype(jnp.bfloat16), (0, 2, 1, 3))


def run(q, k, v):
  tokens = q.shape[1]
  if q.shape[3] != 128:
    return _attn_dense(q, k, v)
  bq = 1024 if tokens >= 4096 else 512
  if tokens % bq != 0:
    return _attn_dense(q, k, v)
  return _attn_pallas(q, k, v, bq)

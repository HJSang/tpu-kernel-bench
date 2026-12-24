"""Qwen3-MoE selected experts via one sorted grouped GEMM per projection (megablox)."""
import jax
import jax.numpy as jnp
from jax.experimental.pallas.ops.tpu.megablox import gmm

BF16 = jnp.bfloat16
F32 = jnp.float32


def _tiling(n_pairs, experts, k, n):
  """Static (m, k, n) tile sizes from shapes only.

  Each m-tile visit streams a whole expert matrix, so the tile is grown with the
  mean number of rows per expert (fewer, fuller tiles per expert) and shrunk when
  groups are tiny (a padded tile is wasted compute).
  """
  avg = n_pairs // max(experts, 1)
  if avg >= 384:
    tm = 512
  elif avg >= 16:
    tm = 256
  else:
    tm = 128
  tk = 256 if (k % 256 == 0) else 128
  tn = 512 if (n % 512 == 0) else (256 if (n % 256 == 0) else 128)
  return (tm, tk, tn)


def run(x, topk_ids, topk_weights, w_gate_up, w_down):
  tokens, hidden = x.shape
  top_k = topk_ids.shape[1]
  experts = w_gate_up.shape[0]
  inter = w_down.shape[1]
  n_pairs = tokens * top_k
  interp = jax.default_backend() != "tpu"

  tm, tk, tn = _tiling(n_pairs, experts, hidden, 2 * inter)
  m = -(-n_pairs // tm) * tm
  pad = m - n_pairs

  flat = topk_ids.reshape(-1)
  order = jnp.argsort(flat)
  # Pad the sorted rows up to a multiple of the m tile; the pad rows join the last
  # group (their results are discarded) so that every row of `m` is covered.
  sorted_rows = jnp.concatenate([order, jnp.zeros((pad,), order.dtype)])
  counts = jnp.bincount(flat, length=experts).astype(jnp.int32)
  counts = counts.at[experts - 1].add(pad)

  lhs = jnp.take(x, sorted_rows // top_k, axis=0)  # [m, hidden] bf16

  gu = gmm(lhs, w_gate_up, counts, preferred_element_type=BF16,
           tiling=(tm, tk, tn), interpret=interp)
  gate = gu[:, :inter].astype(F32)
  up = gu[:, inter:].astype(F32)
  hid = (jax.nn.silu(gate).astype(BF16).astype(F32) * up).astype(BF16)

  td = _tiling(n_pairs, experts, inter, hidden)
  y = gmm(hid, w_down, counts, preferred_element_type=BF16,
          tiling=td, interpret=interp)

  w = jnp.take(topk_weights.reshape(-1), order, axis=0).astype(F32)
  contrib = (y[:n_pairs].astype(F32) * w[:, None]).astype(BF16)

  inv = jnp.argsort(order)
  pair_major = jnp.take(contrib, inv, axis=0).astype(F32)
  out = pair_major.reshape(tokens, top_k, hidden).sum(axis=1)
  return out.astype(BF16)

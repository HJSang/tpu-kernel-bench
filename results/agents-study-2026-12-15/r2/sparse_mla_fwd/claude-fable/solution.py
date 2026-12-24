"""SparseMLA forward: one TensorCore Pallas kernel, dense-per-sequence with count masks.

Instead of gathering top-k rows per token, each sequence's pages are dequantized once
(lazily, in 128-position chunks, only as far as the largest selected index needs) into a
VMEM scratch, and every query token attends over those chunks with a per-position
multiplicity mask built from its top-k indices by a tiny one-hot matmul.
"""

import functools

import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp

NOPE_DIM = 448
NOPE_SCALE_PERIOD = 64
_PAGE = 16      # tokens per page handled by the kernel
_PPC = 8        # pages per chunk
_CH = _PAGE * _PPC  # 128 positions per chunk
_NEG = -1e30


def _dot(a, b, rhs_dim):
  return lax.dot_general(
      a, b, (((1,), (rhs_dim,)), ((), ())), preferred_element_type=jnp.float32
  )


def _kernel(
    cu_ref,      # SMEM i32[S + 1]
    dist_ref,    # SMEM i32[3]
    pt_ref,      # SMEM i32[S * pps]
    tmax_ref,    # SMEM i32[T]
    topk_ref,    # i32[T, 8, K] (each token's row repeated 8 times)
    q_ref,       # bf16[T, H, 512]
    nope_ref,    # i32[P, 16, 128]
    rope_ref,    # i32[P, 4, 128]
    swa_ref,     # bf16[T, H, 512]
    lm_ref,      # f32[T, 2, H, 128] (swa_l, swa_m broadcast over lanes)
    sinks_ref,   # f32[H, 128] (sinks broadcast over lanes)
    out_ref,     # bf16[T, H, 512]
    scr_rope,    # i32[32, 128]
    perm_ref,    # bf16[128, 128]
    kv_ref,      # bf16[NC * 128, 512]
    *,
    num_seqs,
    pps,
    nc,
    ncp,
):
  topk = topk_ref.shape[-1]
  bf16 = jnp.bfloat16
  f32 = jnp.float32

  # Row permutation taking the rope block from (c4, page, r) row order to the
  # natural (page, r, c4) order of the nope rows: natural row i reads row
  # 32 (i % 4) + i // 4.
  prow = lax.broadcasted_iota(jnp.int32, (_CH, _CH), 0)
  pcol = lax.broadcasted_iota(jnp.int32, (_CH, _CH), 1)
  psrc = jnp.left_shift(jnp.bitwise_and(prow, 3), 5) + jnp.right_shift(prow, 2)
  perm_ref[...] = jnp.where(pcol == psrc, 1.0, 0.0).astype(bf16)

  def gather_dequant(s, c):
    pages = [
        pt_ref[s * pps + min(c * _PPC + p, pps - 1)] for p in range(_PPC)
    ]
    for p in range(_PPC):
      scr_rope[pl.ds(4 * p, 4), :] = rope_ref[pages[p]]
    words = jnp.concatenate([nope_ref[pg] for pg in pages], axis=0)  # [128,128]

    planes = [
        lax.shift_right_logical(words, 8 * b).astype(jnp.uint8) for b in range(4)
    ]
    tail = pltpu.bitcast(planes[3], jnp.float8_e8m0fnu).astype(bf16)
    lane = lax.broadcasted_iota(jnp.int32, tail.shape, 1)
    tile = jnp.where(
        lane < NOPE_SCALE_PERIOD, pltpu.roll(tail, NOPE_SCALE_PERIOD, 1), tail
    )
    scaled = [
        (pltpu.bitcast(plane, jnp.float8_e4m3fn).astype(bf16) * tile).astype(bf16)
        for plane in planes
    ]

    # Rope: word k of a token = bf16 k (low half) | bf16 k + 32 (high half). A
    # bf16 is the top half of the f32 with the same value.
    rw = scr_rope[...]  # [32, 128] i32, row 4 page + r, lanes 32 c4 + k
    lo = pltpu.bitcast(lax.shift_left(rw, 16), f32).astype(bf16)
    hi = pltpu.bitcast(jnp.bitwise_and(rw, jnp.int32(-65536)), f32).astype(bf16)
    lane32 = lax.broadcasted_iota(jnp.int32, lo.shape, 1)
    blocks = []
    for c4 in range(4):
      sx = (64 - 32 * c4) % 128
      sy = (96 - 32 * c4) % 128
      x = pltpu.roll(lo, sx, 1) if sx else lo
      y = pltpu.roll(hi, sy, 1) if sy else hi
      blocks.append(jnp.where(lane32 < 96, x, y))
    rope_slot = jnp.concatenate(blocks, axis=0)  # [128, 128], lanes 64: valid
    rope = _dot(perm_ref[...], rope_slot, 0).astype(bf16)  # natural row order
    last = jnp.where(lane < NOPE_SCALE_PERIOD, scaled[3], rope)

    rows = pl.ds(c * _CH, _CH)
    kv_ref[rows, pl.ds(0, 128)] = scaled[0]
    kv_ref[rows, pl.ds(128, 128)] = scaled[1]
    kv_ref[rows, pl.ds(256, 128)] = scaled[2]
    kv_ref[rows, pl.ds(384, 128)] = last

  def attention(t, n, counts, penalty):
    q = q_ref[t]  # [H, 512] bf16
    kv = kv_ref[pl.ds(0, n * _CH), :]  # [n * 128, 512] bf16
    s = _dot(q, kv, 1)  # [H, n * 128] f32
    l_prev = lm_ref[t, 0]  # [H, 128], lanes equal
    m_prev = lm_ref[t, 1]
    sms = [
        s[:, c * _CH:(c + 1) * _CH] + penalty[c:c + 1, :] for c in range(n)
    ]
    rowmax = jnp.max(sms[0], axis=1, keepdims=True)
    for sm in sms[1:]:
      rowmax = jnp.maximum(rowmax, jnp.max(sm, axis=1, keepdims=True))
    m = jnp.maximum(m_prev, rowmax)  # [H, 128]
    ps = [jnp.exp(sms[c] - m) * counts[c:c + 1, :] for c in range(n)]
    l_sum = jnp.sum(ps[0], axis=1, keepdims=True)
    for p in ps[1:]:
      l_sum = l_sum + jnp.sum(p, axis=1, keepdims=True)
    pb = [p.astype(bf16) for p in ps]
    p_all = pb[0] if n == 1 else jnp.concatenate(pb, axis=1)
    pv = _dot(p_all, kv, 0)  # [H, 512] f32
    prev_scale = jnp.exp(m_prev - m)
    l_tot = l_prev * prev_scale + l_sum + jnp.exp(sinks_ref[...] - m)
    inv = 1.0 / l_tot
    acc = swa_ref[t].astype(f32) * jnp.concatenate([prev_scale] * 4, axis=1) + pv
    out_ref[t] = (acc * jnp.concatenate([inv] * 4, axis=1)).astype(bf16)

  def seq_body(s, carry):
    valid = s < dist_ref[2]
    lo_t = cu_ref[s]
    hi_t = jnp.where(valid, cu_ref[s + 1], lo_t)

    def tok_body(t, done):
      need = jnp.clip(jnp.right_shift(tmax_ref[t], 7) + 1, 1, nc)

      for c in range(nc):
        @pl.when(jnp.logical_and(done <= c, need > c))
        def _(c=c):
          gather_dequant(s, c)

      # Multiplicity of every (chunk, position) among this token's top-k
      # entries: the product of two one-hot matrices on the MXU. -1 entries
      # match no chunk.
      idx8 = topk_ref[t]  # [8, K] i32, rows equal
      idx1 = idx8[0:1, :]
      if ncp == 8:
        chunk = jnp.right_shift(idx8, 7)
      else:
        chunk = jnp.right_shift(idx1, 7)
      hm = jnp.where(
          chunk == lax.broadcasted_iota(jnp.int32, (ncp, topk), 0), 1.0, 0.0
      ).astype(bf16)
      lmat = jnp.where(
          jnp.bitwise_and(idx1, _CH - 1)
          == lax.broadcasted_iota(jnp.int32, (_CH, topk), 0),
          1.0, 0.0,
      ).astype(bf16)
      counts = _dot(hm, lmat, 1)  # [ncp, 128] f32
      penalty = jnp.where(counts > 0.0, 0.0, _NEG)

      for n in range(1, nc + 1):
        @pl.when(need == n)
        def _(n=n):
          attention(t, n, counts, penalty)

      return jnp.maximum(done, need)

    lax.fori_loop(lo_t, hi_t, tok_body, jnp.int32(0))
    return carry

  lax.fori_loop(0, num_seqs, seq_body, jnp.int32(0))


def _run_kernel(q, cache_kv_nope, cache_kv_rope, topk_indices, page_indices,
                cu_q_lens, distribution, attention_sinks, swa_accumulation,
                swa_l, swa_m):
  num_tokens, num_heads, head_dim = q.shape
  topk = topk_indices.shape[1]
  num_seqs = cu_q_lens.shape[0] - 1
  pps = page_indices.shape[0] // num_seqs
  nc = -(-pps // _PPC)
  ncp = -(-nc // 8) * 8

  tmax = jnp.max(topk_indices, axis=1)
  topk8 = jnp.broadcast_to(topk_indices[:, None, :], (num_tokens, 8, topk))
  lm = jnp.broadcast_to(
      jnp.stack([swa_l, swa_m], axis=1)[..., None],
      (num_tokens, 2, num_heads, 128),
  )
  sinks = jnp.broadcast_to(attention_sinks[:, None], (num_heads, 128))

  smem = pl.BlockSpec(memory_space=pltpu.SMEM)
  vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
  kwargs = {}
  if jax.default_backend() != "tpu":
    kwargs["interpret"] = pltpu.InterpretParams()
  return pl.pallas_call(
      functools.partial(_kernel, num_seqs=num_seqs, pps=pps, nc=nc, ncp=ncp),
      out_shape=jax.ShapeDtypeStruct(q.shape, q.dtype),
      in_specs=[smem, smem, smem, smem, vmem, vmem, vmem, vmem, vmem, vmem, vmem],
      out_specs=vmem,
      scratch_shapes=[
          pltpu.VMEM((_CH // 4, 128), jnp.int32),
          pltpu.VMEM((_CH, _CH), jnp.bfloat16),
          pltpu.VMEM((nc * _CH, head_dim), jnp.bfloat16),
      ],
      compiler_params=pltpu.CompilerParams(vmem_limit_bytes=48 * 1024 * 1024),
      name="sparse_mla_dense",
      **kwargs,
  )(cu_q_lens, distribution, page_indices, tmax, topk8, q, cache_kv_nope,
    cache_kv_rope, swa_accumulation, lm, sinks)


def _dequantize_cache(cache_kv_nope, cache_kv_rope):
  num_pages, page_size, _ = cache_kv_nope.shape
  words = lax.bitcast_convert_type(cache_kv_nope, jnp.uint32)
  slabs = jnp.stack(
      [((words >> (8 * b)) & 0xFF).astype(jnp.uint8) for b in range(4)],
      axis=-2,
  ).reshape(num_pages, page_size, 512)
  quant = lax.bitcast_convert_type(
      slabs[..., :NOPE_DIM], jnp.float8_e4m3fn
  ).reshape(
      num_pages, page_size, NOPE_DIM // NOPE_SCALE_PERIOD, NOPE_SCALE_PERIOD
  )
  scales = lax.bitcast_convert_type(slabs[..., NOPE_DIM:], jnp.float8_e8m0fnu)
  nope = (
      quant.astype(jnp.bfloat16) * scales[..., None, :].astype(jnp.bfloat16)
  ).reshape(num_pages, page_size, NOPE_DIM)
  rope_words = lax.bitcast_convert_type(
      cache_kv_rope.reshape(num_pages, page_size, 32), jnp.uint32
  )
  rope_bits = jnp.concatenate(
      [rope_words & 0xFFFF, rope_words >> 16], axis=-1
  ).astype(jnp.uint16)
  rope = lax.bitcast_convert_type(rope_bits, jnp.bfloat16)
  return jnp.concatenate([nope, rope], axis=-1)


def _run_xla(q, cache_kv_nope, cache_kv_rope, topk_indices, page_indices,
             cu_q_lens, distribution, attention_sinks, swa_accumulation, swa_l,
             swa_m):
  """Plain-XLA path for layouts the kernel does not cover."""
  kv = _dequantize_cache(cache_kv_nope, cache_kv_rope)
  max_num_tokens = q.shape[0]
  _, page_size, _ = cache_kv_nope.shape
  max_num_seqs = cu_q_lens.shape[0] - 1
  pages_per_seq = page_indices.shape[0] // max_num_seqs
  page_table = page_indices.reshape(max_num_seqs, pages_per_seq)
  valid_seq = jnp.arange(max_num_seqs, dtype=jnp.int32) < distribution[2]
  tokens_per_seq = jnp.where(valid_seq, cu_q_lens[1:] - cu_q_lens[:-1], 0)
  seq_ids = jnp.repeat(
      jnp.arange(max_num_seqs, dtype=jnp.int32), tokens_per_seq,
      total_repeat_length=max_num_tokens,
  )
  valid = topk_indices != -1
  safe = jnp.where(valid, topk_indices, 0)
  physical_pages = jnp.take_along_axis(
      page_table[seq_ids], jnp.clip(safe // page_size, 0, pages_per_seq - 1),
      axis=-1,
  )
  gathered = kv[physical_pages, safe % page_size]
  gathered = jnp.where(valid[..., None], gathered, 0)
  logits = jnp.einsum(
      "lhd,lkd->lhk", q, gathered, preferred_element_type=jnp.float32
  )
  logits = jnp.where(valid[:, None, :], logits, jnp.finfo(jnp.float32).min)
  m = jnp.maximum(swa_m, logits.max(axis=-1))
  previous_scale = jnp.exp(swa_m - m)
  probabilities = jnp.exp(logits - m[..., None])
  denominator = (
      swa_l * previous_scale + probabilities.sum(axis=-1)
      + jnp.exp(attention_sinks[None, :] - m)
  )
  numerator = (
      swa_accumulation.astype(jnp.float32) * previous_scale[..., None]
      + jnp.einsum(
          "lhk,lkd->lhd", probabilities, gathered,
          preferred_element_type=jnp.float32,
      )
  )
  return (numerator / denominator[..., None]).astype(q.dtype)


def run(q, cache_kv_nope, cache_kv_rope, topk_indices, page_indices,
        cu_q_lens, distribution, attention_sinks, swa_accumulation, swa_l,
        swa_m):
  num_pages, page_size, _ = cache_kv_nope.shape
  num_seqs = cu_q_lens.shape[0] - 1
  pps = page_indices.shape[0] // num_seqs
  nc = -(-pps // _PPC)
  cache_bytes = (cache_kv_nope.size + cache_kv_rope.size) * 4
  io_bytes = 3 * q.size * 2 + 2 * swa_l.size * 512
  fits = cache_bytes + io_bytes + nc * _CH * 512 * 2 < 40 * 1024 * 1024
  args = (q, cache_kv_nope, cache_kv_rope, topk_indices, page_indices,
          cu_q_lens, distribution, attention_sinks, swa_accumulation, swa_l,
          swa_m)
  if (page_size == _PAGE and cache_kv_rope.shape[1] == _PAGE // 4
      and q.shape[-1] == 512 and nc <= 16 and fits):
    return _run_kernel(*args)
  return _run_xla(*args)

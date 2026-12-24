# Copyright 2026 Google LLC. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""TPU-Friendly MLA Ragged Paged Attention TensorCore kernel."""

import functools
import math

import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc
import jax.numpy as jnp

_INTERPRET = pltpu.InterpretParams() if jax.default_backend() != "tpu" else None

# Cache layout and shared helpers.
def as_u8_slabs(ref):
  if ref.dtype.itemsize != 4:
    return ref
  num_pages, rows, lanes = ref.shape
  return ref.bitcast(jnp.uint8).reshape(num_pages, rows, 4, lanes)

def cdiv(a, b):
  assert b != 0
  return (a + b - 1) // b


def align_to(x, a):
  return cdiv(x, a) * a


def get_dtype_bitwidth(dtype):
  return jax.dtypes.itemsize_bits(dtype)


def get_dtype_packing(dtype):
  bits = get_dtype_bitwidth(dtype)
  return 32 // bits


def _largest_divisor(x: int, cap: int) -> int:
  """Largest divisor of ``x`` that is <= ``cap``."""
  for candidate in range(min(x, cap), 0, -1):
    if x % candidate == 0:
      return candidate
  return 1


_GATHER_PAGE_CHUNK = 128


def _gather_page_ids_kernel(windows_ref, logical_ref, out_ref, *, num_chunks):
  logical = logical_ref[...]  # i32[block_tokens, topk]
  out = jnp.zeros_like(logical)
  for c in range(num_chunks):
    window_chunk = windows_ref[
        :, c * _GATHER_PAGE_CHUNK : (c + 1) * _GATHER_PAGE_CHUNK
    ]  # i32[block_tokens, 128]
    local = logical - c * _GATHER_PAGE_CHUNK
    gathered = jnp.take_along_axis(
        window_chunk, jnp.clip(local, 0, _GATHER_PAGE_CHUNK - 1), axis=1
    )
    out = jnp.where((local >= 0) & (local < _GATHER_PAGE_CHUNK), gathered, out)
  out_ref[...] = out


def gather_page_ids(
    page_indices: jax.Array,  # i32[max_num_seqs * pages_per_seq]
    seq_page_ids: jax.Array,  # i32[num_tokens, topk]  (logical page within seq)
    seq_ids_segment: jax.Array,  # i32[num_tokens]  (token -> seq id)
    max_num_seqs: int,
    *,
    block_tokens: int = 8,
) -> jax.Array:
  """Gathers physical page ids for the CSA top-k tokens."""
  num_tokens, topk = seq_page_ids.shape
  pages_per_seq = page_indices.shape[0] // max_num_seqs
  num_chunks = cdiv(pages_per_seq, _GATHER_PAGE_CHUNK)
  padded_pps = num_chunks * _GATHER_PAGE_CHUNK

  page_table = page_indices.reshape(max_num_seqs, pages_per_seq)
  if padded_pps != pages_per_seq:
    page_table = jnp.pad(page_table, ((0, 0), (0, padded_pps - pages_per_seq)))
  # Per-token page-table window. This is a whole-row gather.
  windows = page_table[seq_ids_segment]  # i32[num_tokens, padded_pps]
  logical = jnp.clip(seq_page_ids, 0, pages_per_seq - 1)

  padded_tokens = align_to(num_tokens, block_tokens)
  if padded_tokens != num_tokens:
    pad = padded_tokens - num_tokens
    windows = jnp.pad(windows, ((0, pad), (0, 0)))
    logical = jnp.pad(logical, ((0, pad), (0, 0)))

  out = pl.pallas_call(
      functools.partial(_gather_page_ids_kernel, num_chunks=num_chunks),
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=0,
          in_specs=[
              pl.BlockSpec((block_tokens, padded_pps), lambda t: (t, 0)),
              pl.BlockSpec((block_tokens, topk), lambda t: (t, 0)),
          ],
          out_specs=pl.BlockSpec((block_tokens, topk), lambda t: (t, 0)),
          grid=(padded_tokens // block_tokens,),
      ),
      interpret=_INTERPRET,
      out_shape=jax.ShapeDtypeStruct((padded_tokens, topk), jnp.int32),
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=("arbitrary",),
          disable_bounds_checks=True,
      ),
      name="gather_page_ids",
  )(windows, logical)
  return out[:num_tokens]


# DSV4 FP8 nope layout: 448 e4m3 values, then one e8m0 scale per lane of a
# 64-lane period -- 64 quantization groups of 7 dims, group j holding the dims
# {j, j + 64, ... j + 384}. The 64 scale bytes fill the row's padding, so the
# record is still 448 + 64 = 512 bytes.
NOPE_DIM = 448
NOPE_SCALE_PERIOD = 64


def dequant_dsv4_fp8(words: jax.Array) -> jax.Array:
  """Dequantize gathered NoPE records to BF16 [rows, NOPE_DIM].

  Each byte plane is converted on its own and the planes are joined along lanes,
  which is the record in dim order; a uint8 [4 rows, 128] -> [rows, 512] reshape
  first would relayout every byte across sublanes.

  Args:
    words: int32 [rows, 128], byte b of word w holding record byte 128 b + w
      (see `csa_cache_layout`).

  Returns:
    Dequantized BF16 NoPE array of shape [rows, NOPE_DIM].
  """
  planes = [
      lax.shift_right_logical(words, 8 * b).astype(jnp.uint8) for b in range(4)
  ]
  # scales[d] = scales[d % 64]; the 64 scale bytes are the upper half of
  # plane 3.
  tail = pltpu.bitcast(planes[3], jnp.float8_e8m0fnu).astype(jnp.bfloat16)
  lane = lax.broadcasted_iota(jnp.int32, tail.shape, 1)
  tile = jnp.where(
      lane < NOPE_SCALE_PERIOD, pltpu.roll(tail, NOPE_SCALE_PERIOD, 1), tail
  )
  scaled_planes = [
      (
          pltpu.bitcast(plane, jnp.float8_e4m3fn).astype(jnp.bfloat16) * tile
      ).astype(jnp.bfloat16)
      for plane in planes
  ]
  return jnp.concatenate(scaled_planes, axis=1)[:, :NOPE_DIM]


def prepare_q_inputs(
    q: jax.Array,  # [max_num_tokens, actual_num_q_heads, actual_head_dim],
    *,
    min_head_align: int = 1,
):
  _, actual_num_q_heads, actual_head_dim = q.shape
  q_packing = get_dtype_packing(q.dtype)
  num_q_heads = align_to(actual_num_q_heads, max(q_packing, min_head_align))
  head_dim = align_to(actual_head_dim, 128)
  if num_q_heads == actual_num_q_heads and head_dim == actual_head_dim:
    return q
  return jnp.pad(
      q,
      (
          (0, 0),
          (0, num_q_heads - actual_num_q_heads),
          (0, head_dim - actual_head_dim),
      ),
      constant_values=0,
  )


def prepare_swa_inputs(
    swa_accumution: jax.Array,  # [max_num_tokens, num_q_heads, head_dim]
    swa_l: jax.Array,  # [max_num_tokens, num_q_heads]
    swa_m: jax.Array,  # [max_num_tokens, num_q_heads]
    *,
    min_head_align: int = 1,
):
  _, actual_num_q_heads, actual_head_dim = swa_accumution.shape
  swa_packing = get_dtype_packing(swa_accumution.dtype)
  num_q_heads = align_to(actual_num_q_heads, max(swa_packing, min_head_align))
  head_dim = align_to(actual_head_dim, 128)
  if num_q_heads != actual_num_q_heads or head_dim != actual_head_dim:
    swa_accumution = jnp.pad(
        swa_accumution,
        (
            (0, 0),
            (0, num_q_heads - actual_num_q_heads),
            (0, head_dim - actual_head_dim),
        ),
        constant_values=0,
    )
  num_l_heads = align_to(num_q_heads, 128)
  if num_l_heads != actual_num_q_heads:
    swa_l = jnp.pad(
        swa_l,
        (
            (0, 0),
            (0, num_l_heads - actual_num_q_heads),
        ),
        constant_values=0,
    )
    swa_m = jnp.pad(
        swa_m,
        (
            (0, 0),
            (0, num_l_heads - actual_num_q_heads),
        ),
        constant_values=0,
    )
  return swa_accumution, swa_l, swa_m


def prepare_outputs(
    out,  # [max_num_tokens, num_q_heads, head_dim]
    actual_num_q_heads: int,
    actual_head_dim: int,
):
  return out[:, :actual_num_q_heads, :actual_head_dim]




_HI16_MASK = -65536  # int32 0xFFFF0000: the high bf16 half of a word.


def _pow2_floor(x: int) -> int:
  """Returns the largest power of two <= `x`."""
  return 1 << (x.bit_length() - 1)


def _divmod_static(x: jax.Array, d: int) -> tuple[jax.Array, jax.Array]:
  """Returns `(x // d, x % d)` for non-negative `x`, using shifts if possible."""
  if d & (d - 1) == 0:
    return lax.shift_right_logical(x, d.bit_length() - 1), lax.bitwise_and(
        x, d - 1
    )
  return x // d, x % d


def _pad_rows(x: jax.Array, num_rows: int, value=0) -> jax.Array:
  """Pads axis 0 of `x` up to `num_rows` rows with `value`."""
  pad = num_rows - x.shape[0]
  if pad == 0:
    return x
  return jnp.pad(x, [(0, pad)] + [(0, 0)] * (x.ndim - 1), constant_values=value)


def _zero_non_finite(x: jax.Array) -> jax.Array:
  """Zeroes NaN / inf values decoded from unwritten or overlaid cache bytes."""
  return jnp.where(jnp.abs(x) <= jnp.finfo(x.dtype).max, x, 0)


def _pack_bf16_pair(lo: jax.Array, hi: jax.Array) -> jax.Array:
  """Packs two bf16 arrays into int32 words (`lo` low half, `hi` high half)."""
  lo_bits = lax.shift_right_logical(
      pltpu.bitcast(lo.astype(jnp.float32), jnp.int32), 16
  )
  hi_bits = jnp.bitwise_and(
      pltpu.bitcast(hi.astype(jnp.float32), jnp.int32), _HI16_MASK
  )
  return jnp.bitwise_or(lo_bits, hi_bits)


def _unpack_bf16_pair(words: jax.Array) -> tuple[jax.Array, jax.Array]:
  """Inverse of `_pack_bf16_pair`."""
  lo = pltpu.bitcast(jnp.left_shift(words, 16), jnp.float32)
  hi = pltpu.bitcast(jnp.bitwise_and(words, _HI16_MASK), jnp.float32)
  return lo.astype(jnp.bfloat16), hi.astype(jnp.bfloat16)


def _rope_words_to_f32_bits(w: jax.Array) -> jax.Array:
  """Expands RoPE words (token in lanes 0..31) to f32 bits in lanes 0..63."""
  lane = lax.broadcasted_iota(jnp.int32, w.shape, 1)
  return jnp.where(
      lane < 32,
      jnp.left_shift(w, 16),
      jnp.bitwise_and(pltpu.roll(w, 32, 1), _HI16_MASK),
  )


def _decode_rope_page(rope_i32: jax.Array, page_size: int) -> jax.Array:
  """Unpacks an int32[page_size // 4, 128] RoPE page to bf16[page_size, 64]."""
  u32_parts = [
      _rope_words_to_f32_bits(
          rope_i32 if j == 0 else pltpu.roll(rope_i32, 128 - 32 * j, 1)
      )
      for j in range(4)
  ]
  u32_page = jnp.concatenate(u32_parts, axis=1).reshape(page_size, 128)
  return pltpu.bitcast(u32_page, jnp.float32).astype(jnp.bfloat16)[:, :64]


def _decode_rope_tile(
    bkv_rope_i32: jax.Array, pq_slice: jax.Array, batch_idx: jax.Array
) -> jax.Array:
  """Unpacks gathered int32[bkv_tile, 128] RoPE rows using compact q_k."""
  qk_8xk = lax.bitwise_and(
      lax.shift_right_logical(pq_slice, 2 * batch_idx),
      3,
  )
  q_k = jnp.tile(qk_8xk, (16, 1)).T
  w = bkv_rope_i32
  for j in (1, 2, 3):
    w = jnp.where(q_k == j, pltpu.roll(bkv_rope_i32, 128 - 32 * j, 1), w)
  rope_u32 = _rope_words_to_f32_bits(w)
  return pltpu.bitcast(rope_u32, jnp.float32).astype(jnp.bfloat16)[:, :64]


def _compute_token_counts(
    idx_rows_ref,
    c_vmem_ref,
    *,
    b,
    c_row,
    topk: int,
    num_g: int,
) -> None:
  """Computes per-token top-k multiplicity counts with one-hot MXU matmuls.

  `count[128 * g + r] = sum_k [idx[k] >> 7 == g] * [idx[k] & 127 == r]` is an
  NT matmul of two one-hot matrices whose contraction dim `k` lies along lanes,
  so both are built from one sublane-broadcast index row without any lane
  broadcasts. Negative (invalid) indices match no group and contribute nothing.

  Args:
    idx_rows_ref: int32[batch, topk // 128, 128] logical top-k indices (VMEM).
    c_vmem_ref: float32[batch_or_1, num_g, 8, 128] count scratch (VMEM).
    b: Row of `idx_rows_ref` to read.
    c_row: Row of `c_vmem_ref` to write.
    topk: Number of top-k indices per token.
    num_g: Number of 128-position groups to count.
  """
  num_chunks = topk // 128
  step = 2 if num_chunks % 2 == 0 else 1
  k_chunk = step * 128
  num_g_mm = align_to(num_g, 16)
  r_iota = lax.broadcasted_iota(jnp.int32, (128, k_chunk), 0)
  g_iota = lax.broadcasted_iota(jnp.int32, (num_g_mm, k_chunk), 0)
  counts = jnp.zeros((num_g_mm, 128), jnp.float32)
  for c in range(0, num_chunks, step):
    idx_k = jnp.concatenate(
        [idx_rows_ref[b, pl.ds(c + s, 1), :] for s in range(step)], axis=1
    )
    b_mat = (jnp.bitwise_and(idx_k, 127) == r_iota).astype(jnp.bfloat16)
    a_mat = (jnp.right_shift(idx_k, 7) == g_iota).astype(jnp.bfloat16)
    counts += jnp.einsum(
        "gk,rk->gr", a_mat, b_mat, preferred_element_type=jnp.float32
    )
  for g in range(num_g):
    c_vmem_ref[c_row, g] = jnp.broadcast_to(counts[g : g + 1, :], (8, 128))


def _load_count_tile(c_vmem_ref, b, t, num_q_heads: int) -> jax.Array:
  """Loads float32[num_q_heads, 256] multiplicity counts for 256-token tile."""
  c_8x256 = jnp.concatenate(
      [c_vmem_ref[b, 2 * t], c_vmem_ref[b, 2 * t + 1]], axis=1
  )
  return jnp.tile(c_8x256, (num_q_heads // 8, 1))


def _tc_gather_attention_kernel(
    # Scalar prefetch (SMEM)
    kv_lens_ref,  # int32[padded_tokens] or int32[1]
    # int32[3] (num_valid_tokens, active_seq_pages, active_kv_tiles)
    runtime_counts_ref,
    page_indices_ref,  # int32[total_seq_pages] or int32[1]
    seq_ids_ref,  # int32[padded_tokens] or int32[1]
    active_pages_ref,  # int32[padded_tokens] or int32[1]
    # Inputs
    attention_sinks_ref,  # float32[num_q_heads] (VMEM)
    q_ref,  # [batch_size, num_q_heads, head_dim] (VMEM)
    cache_kv_nope_hbm_ref,  # int32[total_num_pages, page_size, 128] (HBM)
    cache_kv_rope_hbm_ref,  # int32[total_num_pages, page_size // 4, 128] (HBM)
    gather_indices_smem_ref,  # int32[batch_size * topk] (SMEM) or None
    packed_q_vmem_ref,  # int32[1, 8, topk] (VMEM) or None
    idx_rows_ref,  # int32[batch_size, topk // 128, 128] (VMEM) or None
    swa_acc_ref,  # [batch_size, num_q_heads, head_dim] (VMEM)
    swa_l_ref,  # [batch_size, num_l_heads] or [padded_tokens, num_l_heads]
    swa_m_ref,  # [batch_size, num_l_heads] or [padded_tokens, num_l_heads]
    # Output
    o_ref,  # [batch_size, num_q_heads, head_dim] (VMEM)
    # Scratch
    # int32[4, 2 * bkv_tile, 128], int32[4, bkv_tile, 128], or None
    bkv_a_x4_ref,
    bkv_b_x4_ref,  # int32[4, bkv_tile, 128] or None
    vmem_cache_a_ref,  # bf16 dense KV, packed dequant KV, or quant NoPE in VMEM
    vmem_cache_b_ref,  # quant RoPE pages in VMEM, or None
    stage_nope_x2_ref,  # int32[2, page_size, 128] or None
    stage_rope_x2_ref,  # int32[2, page_size // 4, 128] or None
    c_vmem_ref,  # float32[batch_or_1, padded_num_g, 8, 128] or None
    s_scratch_ref,  # float32[batch_size, num_q_heads, 256] or None
    p_scratch_ref,  # q_dtype[batch_size, num_q_heads, 256] or None
    acc_scratch_ref,  # float32[batch_or_1, num_q_heads, head_dim]
    m_scratch_ref,  # float32[batch_or_1, num_q_heads, 128]
    l_scratch_ref,  # float32[batch_or_1, num_q_heads, 128]
    sems,  # DMA((4, 4))
    *,
    sm_scale: float,
    batch_size: int,
    topk: int,
    bkv_tile: int,
    page_size: int,
    pages_per_seq: int,
    max_num_seqs: int,
    num_g: int,
    can_flatten_kv: bool,
    kv_cache_mode: str,
    swa_lm_pipelined: bool,
):
  """TensorCore-native SparseMLA gather and FlashAttention kernel."""
  _, num_q_heads, head_dim = q_ref.shape
  q_dtype = q_ref.dtype
  head_reps = head_dim // 128

  num_valid_tokens = runtime_counts_ref[0]
  active_seq_pages = runtime_counts_ref[1]
  active_kv_tiles = runtime_counts_ref[2]
  batch_start_seq_idx = pl.program_id(0) * batch_size
  active_bs = jnp.clip(num_valid_tokens - batch_start_seq_idx, 0, batch_size)

  hbm_nope_u8 = as_u8_slabs(cache_kv_nope_hbm_ref)
  hbm_rope_u8 = as_u8_slabs(cache_kv_rope_hbm_ref)
  max_phys_page = hbm_nope_u8.shape[0] - 1
  f32_min = jnp.finfo(jnp.float32).min

  def _bcast_heads(x):
    return jnp.broadcast_to(x[..., None], (num_q_heads, 128))

  attention_sinks = _bcast_heads(attention_sinks_ref[...])

  def _mxu_kv(kv):
    return kv.astype(jnp.float32) if q_dtype == jnp.float32 else kv

  def _qk(q, kv):
    return (
        jnp.einsum("nd,md->nm", q, kv, preferred_element_type=jnp.float32)
        * sm_scale
    )

  # ---- Online-softmax state (m, l, acc) in scratch slot `slot`. ----

  def _init_state(b, slot):
    """Seeds the state with the SWA partial result and the attention sink."""
    lm_row = b if swa_lm_pipelined else batch_start_seq_idx + b
    swa_l = _bcast_heads(swa_l_ref[lm_row, :num_q_heads])
    swa_m = _bcast_heads(swa_m_ref[lm_row, :num_q_heads])
    m_init = jnp.maximum(jnp.maximum(swa_m, attention_sinks), f32_min)
    exp_swa = jnp.exp(swa_m - m_init)
    m_scratch_ref[slot] = m_init
    l_scratch_ref[slot] = swa_l * exp_swa + jnp.exp(attention_sinks - m_init)
    acc_scratch_ref[slot] = swa_acc_ref[b].astype(jnp.float32) * jnp.tile(
        exp_swa, (1, head_reps)
    )

  def _softmax_update(s, slot, weight=None):
    """Updates m and l of `slot`; returns (p, alpha) to rescale acc by."""
    m_prev = m_scratch_ref[slot]
    m_tile = jnp.broadcast_to(
        jnp.max(s, axis=1, keepdims=True), (num_q_heads, 128)
    )
    m_new = jnp.maximum(m_prev, m_tile)
    alpha = jnp.exp(m_prev - m_new)
    p = jnp.exp(s - jnp.tile(m_new, (1, s.shape[1] // 128)))
    if weight is not None:
      p = weight * p
    p_sum = jnp.broadcast_to(
        jnp.sum(p, axis=1, keepdims=True), (num_q_heads, 128)
    )
    l_scratch_ref[slot] = l_scratch_ref[slot] * alpha + p_sum
    m_scratch_ref[slot] = m_new
    return p, alpha

  def _flash_step(s, bkv, weight=None):
    """One FlashAttention-2 step over a KV tile into state slot 0."""
    p, alpha = _softmax_update(s, 0, weight)
    pv = jnp.einsum(
        "nm,md->nd",
        p.astype(bkv.dtype),
        bkv,
        preferred_element_type=jnp.float32,
    )
    acc_scratch_ref[0] = (
        acc_scratch_ref[0] * jnp.tile(alpha, (1, head_reps)) + pv
    )

  def _finalize(slot):
    acc = acc_scratch_ref[slot]
    l = jnp.tile(l_scratch_ref[slot], (1, head_reps))
    if q_dtype == jnp.float32:
      return lax.div(acc, l)
    return (acc * pltpu.reciprocal(l, approx=True)).astype(q_dtype)

  def _count_tokens(b, c_row):
    _compute_token_counts(
        idx_rows_ref, c_vmem_ref, b=b, c_row=c_row, topk=topk, num_g=num_g
    )

  # ---- Double-buffered whole-page HBM -> VMEM staging. ----

  # (HBM source, VMEM stage, semaphore row) for the NoPE and RoPE pages.
  stage_copies = ()
  if stage_nope_x2_ref is not None:
    stage_copies = (
        (hbm_nope_u8, as_u8_slabs(stage_nope_x2_ref), 2),
        (hbm_rope_u8, as_u8_slabs(stage_rope_x2_ref), 3),
    )

  def _start_page(lp_global, buf):
    phys_p = jnp.clip(page_indices_ref[lp_global], 0, max_phys_page)
    for src, dst, sem_row in stage_copies:
      pltpu.make_async_copy(
          src.at[phys_p], dst.at[buf], sems.at[sem_row, buf]
      ).start()

  def _wait_page(buf):
    for _, dst, sem_row in stage_copies:
      pltpu.make_async_copy(
          dst.at[buf], dst.at[buf], sems.at[sem_row, buf]
      ).wait()

  def _stream_pages(
      num_pages,
      page_base,
      body,
      *,
      start_buf=0,
      first_started=False,
      then_start=None,
  ):
    """Streams pages `page_base + [0, num_pages)`; calls body(lp, kv_bf16).

    Args:
      num_pages: Number of pages to stream.
      page_base: Index into `page_indices_ref` of the first page.
      body: Called with the local page index and the decoded bf16 page.
      start_buf: Stage buffer holding (or to hold) the first page.
      first_started: Whether the first page DMA was already started.
      then_start: Optional `(cond, lp_global)`; if `cond`, the last page
        prefetches page `lp_global` into the next stage buffer.
    """
    if not first_started:
      _start_page(page_base, start_buf)

    @pl.loop(0, num_pages)
    def _page_loop(lp):
      buf = lax.bitwise_and(start_buf + lp, 1)
      next_buf = lax.bitwise_and(start_buf + lp + 1, 1)

      @pl.when(lp + 1 < num_pages)
      def _prefetch_next_page():
        _start_page(page_base + lp + 1, next_buf)

      if then_start is not None:
        cond, next_lp_global = then_start

        @pl.when((lp + 1 == num_pages) & cond)
        def _prefetch_after_last_page():
          _start_page(next_lp_global, next_buf)

      _wait_page(buf)
      nope_bf16 = dequant_dsv4_fp8(stage_nope_x2_ref.at[buf][...])
      rope_bf16 = _decode_rope_page(stage_rope_x2_ref.at[buf][...], page_size)
      kv_bf16 = jnp.concatenate([nope_bf16, rope_bf16], axis=-1)
      body(lp, _zero_non_finite(kv_bf16))

  # ---- Mode: VMEM-resident dense attention weighted by top-k counts. ----

  def _dense_vmem_body():
    def _load_dense_kv(t):
      # Re-read from VMEM at each use rather than keeping the tile live.
      return _mxu_kv(vmem_cache_a_ref[pl.ds(t * 256, 256), :])

    @pl.when(pl.program_id(0) == 0)
    def _preload_dense_pages():
      @pl.when(
          (active_kv_tiles > 0)
          & (active_seq_pages * page_size < active_kv_tiles * 256)
      )
      def _zero_partial_tail_tile():
        vmem_cache_a_ref[pl.ds((active_kv_tiles - 1) * 256, 256), :] = (
            jnp.zeros((256, head_dim), jnp.bfloat16)
        )

      @pl.when(active_seq_pages > 0)
      def _load_and_dequant_dense():
        def _store_page(lp, kv_bf16):
          vmem_cache_a_ref[pl.ds(lp * page_size, page_size), :] = kv_bf16

        _stream_pages(active_seq_pages, 0, _store_page)

    @pl.when(active_bs > 0)
    def _run_dense_batch():
      @pl.loop(0, active_bs)
      def _init_and_count_loop(b):
        _init_state(b, b)

        @pl.when(active_kv_tiles > 0)
        def _():
          _count_tokens(b, b)

      @pl.loop(active_bs, batch_size)
      def _zero_inactive_scratch(b):
        m_scratch_ref[b] = jnp.zeros((num_q_heads, 128), jnp.float32)
        l_scratch_ref[b] = jnp.ones((num_q_heads, 128), jnp.float32)
        p_scratch_ref[b] = jnp.zeros((num_q_heads, 256), p_scratch_ref.dtype)
        acc_scratch_ref[b] = jnp.zeros((num_q_heads, head_dim), jnp.float32)

      # Inactive token rows (`b >= active_bs`) only feed their own discarded
      # rows of `s` and are never written by `_write_valid_out`, so `q` needs
      # no masking: `batch_size <= 4` zeroes their counts (`p = 0, alpha = 1`),
      # and `batch_size > 4` keeps `p = 0` from `_zero_inactive_scratch` and
      # sets `alpha = 1`.
      @pl.loop(0, active_kv_tiles)
      def _dense_kv_loop(t):
        q_stacked = q_ref[...].reshape(batch_size * num_q_heads, head_dim)
        s_all = _qk(q_stacked, _load_dense_kv(t))
        s_scratch_ref[...] = s_all.reshape(batch_size, num_q_heads, 256)

        def _softmax_one(b, *, mask_inactive: bool):
          c_b = _load_count_tile(c_vmem_ref, b, t, num_q_heads)
          if mask_inactive:
            c_b = jnp.where(b < active_bs, c_b, 0.0)
          s_b = jnp.where(c_b > 0, s_scratch_ref[b], f32_min)
          p_b, alpha = _softmax_update(s_b, b, weight=c_b)
          # `s_b` is dead now; stash `alpha` in its slot so the accumulator is
          # rescaled in the same pass that adds `p @ v` below.
          s_scratch_ref[b, :, :128] = alpha
          p_scratch_ref[b] = p_b.astype(p_scratch_ref.dtype)

        if batch_size <= 4:
          for b in range(batch_size):
            _softmax_one(b, mask_inactive=True)
        else:

          @pl.loop(0, active_bs)
          def _softmax_b_loop(b):
            _softmax_one(b, mask_inactive=False)

          @pl.loop(active_bs, batch_size)
          def _fill_inactive_alpha(b):
            s_scratch_ref[b, :, :128] = jnp.ones(
                (num_q_heads, 128), jnp.float32
            )

        p_stacked = p_scratch_ref[...].reshape(batch_size * num_q_heads, 256)
        pv_all = jnp.einsum(
            "nm,md->nd",
            p_stacked,
            _load_dense_kv(t),
            preferred_element_type=jnp.float32,
        )
        alpha = jnp.tile(s_scratch_ref[:, :, :128], (1, 1, head_reps))
        acc_scratch_ref[...] = acc_scratch_ref[...] * alpha + pv_all.reshape(
            batch_size, num_q_heads, head_dim
        )

      @pl.loop(0, active_bs)
      def _write_valid_out(b):
        o_ref[b] = _finalize(b)

  # ---- Mode: per-token whole-page streaming of the token's sequence. ----

  def _seq_pages_body():
    num_seq_tokens = active_pages_ref.shape[0]

    # Pages stream through the two stage buffers in one sequence that spans
    # token boundaries: the last page of token `b` prefetches the first page of
    # token `b + 1`, so `start_buf` (carried) is the buffer of a token's page 0.
    def _seq_token_body(b, start_buf):
      tok_idx = batch_start_seq_idx + b
      seq_id = jnp.clip(seq_ids_ref[tok_idx], 0, max_num_seqs - 1)
      seq_page_base = seq_id * pages_per_seq
      act_pages = active_pages_ref[tok_idx]
      prev_pages = active_pages_ref[jnp.maximum(tok_idx - 1, 0)]
      first_page_in_flight = (b > 0) & (prev_pages > 0)
      next_tok_idx = jnp.minimum(tok_idx + 1, num_seq_tokens - 1)
      next_seq_id = jnp.clip(seq_ids_ref[next_tok_idx], 0, max_num_seqs - 1)
      prefetch_next_tok = (b + 1 < active_bs) & (
          active_pages_ref[next_tok_idx] > 0
      )

      # Start the first page DMA early so it overlaps the state init.
      @pl.when((act_pages > 0) & jnp.logical_not(first_page_in_flight))
      def _fetch_first_page():
        _start_page(seq_page_base, start_buf)

      _init_state(b, 0)

      @pl.when(act_pages > 0)
      def _run_seq_pages():
        _count_tokens(b, 0)

        def _attend_page(lp, kv_bf16):
          bkv = _mxu_kv(kv_bf16)
          c_b = _load_count_tile(c_vmem_ref, 0, lp, num_q_heads)
          s = jnp.where(c_b > 0, _qk(q_ref[b], bkv), f32_min)
          _flash_step(s, bkv, weight=c_b)

        _stream_pages(
            act_pages,
            seq_page_base,
            _attend_page,
            start_buf=start_buf,
            first_started=True,
            then_start=(prefetch_next_tok, next_seq_id * pages_per_seq),
        )

      o_ref[b] = _finalize(0)
      return lax.bitwise_and(start_buf + act_pages, 1)

    lax.fori_loop(0, active_bs, _seq_token_body, jnp.int32(0))

  # ---- Modes: 4-buffer lookahead-2 per-row gather of the top-k KV. ----

  def _gather_body():
    num_kv_tiles = topk // bkv_tile
    total_tiles = active_bs * num_kv_tiles

    if kv_cache_mode == "dequant_vmem":

      @pl.when((pl.program_id(0) == 0) & (active_seq_pages > 0))
      def _preload_dequant_pages():
        def _store_packed_page(lp, kv_bf16):
          part_a = _pack_bf16_pair(kv_bf16[:, :128], kv_bf16[:, 256:384])
          part_b = _pack_bf16_pair(kv_bf16[:, 128:256], kv_bf16[:, 384:512])
          interleaved = jnp.concatenate([part_a, part_b], axis=1).reshape(
              2 * page_size, 128
          )
          vmem_cache_a_ref[0, pl.ds(lp * 2 * page_size, 2 * page_size), :] = (
              interleaved
          )

        _stream_pages(active_seq_pages, 0, _store_packed_page)

    elif kv_cache_mode == "quant_vmem":

      @pl.when((pl.program_id(0) == 0) & (active_seq_pages > 0))
      def _preload_quant_pages():
        vmem_nope_u8 = as_u8_slabs(vmem_cache_a_ref)
        vmem_rope_u8 = as_u8_slabs(vmem_cache_b_ref)
        copies = (
            (hbm_nope_u8, vmem_nope_u8, 2),
            (hbm_rope_u8, vmem_rope_u8, 3),
        )

        @pl.loop(0, active_seq_pages)
        def _load_page_loop(lp):
          phys_p = jnp.clip(page_indices_ref[lp], 0, max_phys_page)
          for src, dst, sem_row in copies:
            pltpu.make_async_copy(
                src.at[phys_p], dst.at[lp], sems.at[sem_row, 0]
            ).start()

        for _, dst, sem_row in copies:
          loaded = dst.at[pl.ds(0, active_seq_pages)]
          pltpu.make_async_copy(loaded, loaded, sems.at[sem_row, 0]).wait()

    # Per-row gather sources. `_row_srcs(idx)` returns one source row view per
    # destination buffer in `dst_bufs`; `sem_rows` are their semaphore rows.
    if kv_cache_mode == "dequant_vmem":
      # Packed bf16 rows: 2 x 128 words per token.
      src_deq = vmem_cache_a_ref.bitcast(jnp.uint8).reshape(
          1, vmem_cache_a_ref.shape[1] // 2, 8, 128
      )
      dst_bufs = (bkv_a_x4_ref,)
      dst_views = (
          bkv_a_x4_ref.bitcast(jnp.uint8).reshape(4, bkv_tile, 8, 128),
      )
      sem_rows = (0,)

      def _row_srcs(idx):
        return (src_deq.at[0, idx],)

    else:
      dst_bufs = (bkv_a_x4_ref, bkv_b_x4_ref)
      dst_views = tuple(as_u8_slabs(r) for r in dst_bufs)
      sem_rows = (0, 1)
      in_vmem = kv_cache_mode == "quant_vmem"
      src_nope = vmem_cache_a_ref if in_vmem else cache_kv_nope_hbm_ref
      src_rope = vmem_cache_b_ref if in_vmem else cache_kv_rope_hbm_ref

      if can_flatten_kv:
        nope_flat = src_nope.bitcast(jnp.uint8).reshape(
            1, src_nope.shape[0] * page_size, 4, 128
        )
        rope_flat = src_rope.bitcast(jnp.uint8).reshape(
            1, src_rope.shape[0] * (page_size // 4), 4, 128
        )

        def _row_srcs(idx):
          return (
              nope_flat.at[0, idx],
              rope_flat.at[0, lax.shift_right_logical(idx, 2)],
          )

      else:
        nope_u8 = as_u8_slabs(src_nope)
        rope_u8 = as_u8_slabs(src_rope)

        def _row_srcs(idx):
          p, s = _divmod_static(idx, page_size)
          return (
              nope_u8.at[p, s],
              rope_u8.at[p, lax.shift_right_logical(s, 2)],
          )

    dma_unroll = math.gcd(bkv_tile, 32)
    num_dma_chunks = bkv_tile // dma_unroll

    def _issue_bkv_chunk(step, buf_idx, chunk: int):
      """Issues the gather DMAs for keys [chunk, chunk + 1) * dma_unroll."""
      k0 = step * bkv_tile + chunk * dma_unroll
      idxs = [gather_indices_smem_ref[k0 + j] for j in range(dma_unroll)]
      for j, idx in enumerate(idxs):
        dst_k = chunk * dma_unroll + j
        for src, dst, sem_row in zip(_row_srcs(idx), dst_views, sem_rows):
          pltpu.make_async_copy(
              src, dst.at[buf_idx, dst_k], sems.at[sem_row, buf_idx]
          ).start()

    def _issue_bkv_tile(step, buf_idx):
      for chunk in range(num_dma_chunks):
        _issue_bkv_chunk(step, buf_idx, chunk)

    def _wait_bkv_tile(buf_idx):
      for buf, sem_row in zip(dst_bufs, sem_rows):
        dst = buf.at[buf_idx]
        pltpu.make_async_copy(dst, dst, sems.at[sem_row, buf_idx]).wait()

    def _decode_bkv_chunk(buf_idx, chunk: int) -> jax.Array:
      """Decodes the NoPE part (or full bf16 row) of one chunk of a KV tile."""
      if kv_cache_mode == "dequant_vmem":
        words = bkv_a_x4_ref[
            buf_idx, pl.ds(chunk * 2 * dma_unroll, 2 * dma_unroll), :
        ].reshape(dma_unroll, 256)
        return jnp.concatenate(_unpack_bf16_pair(words), axis=-1)
      return dequant_dsv4_fp8(
          bkv_a_x4_ref[buf_idx, pl.ds(chunk * dma_unroll, dma_unroll), :]
      )

    @pl.when(total_tiles > 0)
    def _run_active_tiles():
      # Look-ahead DMAs past the last tile are clamped to re-fetch it into an
      # idle buffer, so the issue never sits behind a branch and can share a
      # basic block with vector work. The two extra tiles are drained at the
      # end.
      last_step = total_tiles - 1
      _issue_bkv_tile(0, 0)
      _issue_bkv_tile(jnp.minimum(1, last_step), 1)

      @pl.loop(0, total_tiles)
      def _tile_loop(step):
        buf_idx = lax.bitwise_and(step, 3)
        pf_step = jnp.minimum(step + 2, last_step)
        pf_buf_idx = lax.bitwise_and(step + 2, 3)
        b, t = _divmod_static(step, num_kv_tiles)
        _wait_bkv_tile(buf_idx)

        @pl.when(t == 0)
        def _init_token_state():
          _init_state(b, 0)

        kv_len = kv_lens_ref[batch_start_seq_idx + b]
        k_base = t * bkv_tile

        # Interleave this tile's decode with the look-ahead DMA issue so the
        # scalar descriptor pushes co-issue with vector dequant work.
        # VMEM-sourced gathers compete with the decode for VMEM, so issue those
        # up front.
        interleave_issue = kv_cache_mode != "quant_vmem"
        if not interleave_issue:
          _issue_bkv_tile(pf_step, pf_buf_idx)
        chunks = []
        for chunk in range(num_dma_chunks):
          chunks.append(_decode_bkv_chunk(buf_idx, chunk))
          if interleave_issue:
            _issue_bkv_chunk(pf_step, pf_buf_idx, chunk)
        bkv_all = jnp.concatenate(chunks, axis=0)
        if kv_cache_mode != "dequant_vmem":
          pq_slice = packed_q_vmem_ref[0, :, pl.ds(t * bkv_tile, bkv_tile)]
          bkv_rope = _decode_rope_tile(
              bkv_b_x4_ref.at[buf_idx][...], pq_slice, b
          )
          bkv_all = jnp.concatenate([bkv_all, bkv_rope], axis=-1)

        def _update_tile(masked: bool):
          bkv = bkv_all
          if masked:
            k_span_kv = k_base + lax.broadcasted_iota(jnp.int32, bkv.shape, 0)
            bkv = jnp.where(k_span_kv < kv_len, bkv, 0)
          bkv = _mxu_kv(bkv)
          s = _qk(q_ref[b], bkv)
          if masked:
            k_span_s = k_base + lax.broadcasted_iota(jnp.int32, s.shape, 1)
            s = jnp.where(k_span_s < kv_len, s, f32_min)
          _flash_step(s, bkv)

        @pl.when(k_base + bkv_tile <= kv_len)
        def _full_tile():
          _update_tile(masked=False)

        @pl.when((k_base < kv_len) & (k_base + bkv_tile > kv_len))
        def _partial_tile():
          _update_tile(masked=True)

        @pl.when(t == num_kv_tiles - 1)
        def _finalize_token():
          o_ref[b] = _finalize(0)

      _wait_bkv_tile(lax.bitwise_and(total_tiles, 3))
      _wait_bkv_tile(lax.bitwise_and(total_tiles + 1, 3))

  if kv_cache_mode == "dense_vmem":
    _dense_vmem_body()
  elif kv_cache_mode == "seq_pages":
    _seq_pages_body()
  else:
    _gather_body()

  @pl.loop(active_bs, batch_size)
  def _copy_inactive_rows(b):
    o_ref[b] = q_ref[b]


@functools.partial(
    jax.jit,
    static_argnames=(
        "sm_scale",
        "attention_kernel_batch_size",
        "gather_and_attention_chunk_size",
        "vmem_limit_bytes",
    ),
)
def _sparse_mla(
    q: jax.Array,  # [max_num_tokens, actual_num_q_heads, head_dim]
    cache_kv_nope: jax.Array,  # int32[total_num_pages, page_size, 128]
    cache_kv_rope: jax.Array,  # int32[total_num_pages, page_size // 4, 128]
    topk_indices: jax.Array,  # i32[max_num_tokens, csa_topk]
    page_indices: jax.Array,  # i32[max_num_seqs * pages_per_seq]
    cu_q_lens: jax.Array,  # i32[max_num_seqs + 1]
    distribution: jax.Array,  # i32[3]
    attention_sinks: jax.Array,  # float32[actual_num_q_heads]
    swa_accumution: jax.Array,  # bf16[max_num_tokens, num_q_heads, head_dim]
    swa_l: jax.Array,  # float32[max_num_tokens, num_q_heads]
    swa_m: jax.Array,  # float32[max_num_tokens, num_q_heads]
    *,
    sm_scale: float = 1.0,
    gather_and_attention_chunk_size: int = 128,
    attention_kernel_batch_size: int = 16,
    vmem_limit_bytes: int | None = None,
) -> jax.Array:
  """TensorCore MLA ragged paged attention supporting prefill and decode.

  Args:
    q: Query tensor of shape `[max_num_tokens, actual_num_q_heads, head_dim]`.
    cache_kv_nope: Compressed NoPE KV cache of shape `[total_num_pages,
      page_size, 128]` (see `csa_cache_layout`).
    cache_kv_rope: Compressed RoPE KV cache of shape `[total_num_pages,
      page_size // 4, 128]`.
    topk_indices: Top-k KV token indices per query token of shape
      `[max_num_tokens, csa_topk]`.
    page_indices: Flattened page table of shape `[max_num_seqs *
      pages_per_seq]`.
    cu_q_lens: Cumulative query lengths of shape `[max_num_seqs + 1]`.
    distribution: 3-element array `(num_decode, num_decode_and_prefill,
      num_seqs)`.
    attention_sinks: Attention sink logits of shape `[actual_num_q_heads]`.
    swa_accumution: Sliding-window attention accumulator.
    swa_l: Sliding-window attention softmax denominator `l`.
    swa_m: Sliding-window attention running row-max `m`.
    sm_scale: Softmax scale factor applied to `Q @ K^T`.
    gather_and_attention_chunk_size: Unused; accepted for API compatibility with
      the SparseCore kernel.
    attention_kernel_batch_size: Maximum query batch size per Pallas grid step.
    vmem_limit_bytes: Optional VMEM limit in bytes for the Pallas kernel. If
      `None`, defaults to 95% of the device VMEM capacity.

  Returns:
    Attention output tensor of shape
    `[max_num_tokens, actual_num_q_heads, actual_head_dim]`.
  """
  del gather_and_attention_chunk_size
  assert cache_kv_nope.dtype == jnp.int32
  assert cache_kv_rope.dtype == jnp.int32

  _, actual_num_q_heads, actual_head_dim = q.shape

  q = prepare_q_inputs(q, min_head_align=8)
  max_num_tokens, num_q_heads, head_dim = q.shape
  if num_q_heads != actual_num_q_heads:
    attention_sinks = jnp.pad(
        attention_sinks,
        (0, num_q_heads - actual_num_q_heads),
        constant_values=jnp.finfo(attention_sinks.dtype).min,
    )
  assert swa_accumution.dtype == q.dtype
  swa_accumution, swa_l, swa_m = prepare_swa_inputs(
      swa_accumution, swa_l, swa_m, min_head_align=8
  )
  num_l_heads = swa_l.shape[1]

  total_num_pages, page_size, _ = cache_kv_nope.shape
  max_num_seqs = cu_q_lens.shape[0] - 1
  total_seq_pages = page_indices.shape[0]
  assert total_seq_pages % max_num_seqs == 0
  pages_per_seq = total_seq_pages // max_num_seqs
  total_seq_tokens = total_seq_pages * page_size
  topk = topk_indices.shape[-1]
  assert topk >= 128 and topk % 128 == 0

  # ---- KV execution strategy selection. ----
  num_sublanes = 8
  effective_vmem_limit = (
      int(64 * 1024 * 1024 * 0.95)
      if vmem_limit_bytes is None
      else vmem_limit_bytes
  )
  q_elem_bytes = q.dtype.itemsize
  page_table_fits_smem = page_indices.nbytes <= 256 * 1024
  can_use_count_mxu = (
      num_q_heads % 8 == 0 and num_q_heads <= 256 and page_table_fits_smem
  )
  has_kv_reuse = (
      max_num_tokens * topk >= total_seq_tokens * 2
      and page_size % num_sublanes == 0
      and page_table_fits_smem
  )

  dense_bs = _pow2_floor(
      min(
          attention_kernel_batch_size,
          16,
          max_num_tokens,
          max(1, 256 // num_q_heads),
      )
  )
  padded_dense_tokens = max(256, align_to(total_seq_tokens, 256))
  dense_num_g = align_to(padded_dense_tokens // 128, 8)
  idx_rows_bytes_per_tok = (
      align_to(topk // 128, num_sublanes) * 128 * 4
  )
  dense_total_vmem = (
      3 * (2 * dense_bs * num_q_heads * head_dim * q_elem_bytes)
      + 2 * align_to(max_num_tokens, dense_bs) * num_l_heads * 4
      + 2 * dense_bs * idx_rows_bytes_per_tok
      + padded_dense_tokens * head_dim * 2
      + 4 * page_size * 128 * 4
      + dense_bs * dense_num_g * 8 * 128 * 4
      + dense_bs * num_q_heads * 256 * (4 + q_elem_bytes)
      + dense_bs * num_q_heads * (head_dim + 256) * 4
      + 4 * 1024 * 1024
  )
  can_use_dense_vmem = (
      has_kv_reuse
      and can_use_count_mxu
      and total_seq_tokens <= 4096
      and page_size % (2 * num_sublanes) == 0
      and dense_total_vmem <= effective_vmem_limit
  )

  if can_use_dense_vmem:
    batch_size = dense_bs
  else:
    batch_size = _pow2_floor(
        min(attention_kernel_batch_size, 16, max_num_tokens)
    )
    while batch_size > 1 and batch_size * topk * 8 > 256 * 1024:
      batch_size //= 2
  padded_tokens = align_to(max_num_tokens, batch_size)
  num_batches = padded_tokens // batch_size
  swa_lm_pipelined = (batch_size % num_sublanes == 0) or (
      batch_size == padded_tokens
  )

  if can_use_dense_vmem:
    kv_cache_mode = "dense_vmem"
    bkv_tile = 256
  else:
    use_wide_bkv = (
        (num_q_heads <= 64)
        and num_q_heads <= 128
        and topk % 256 == 0
    )
    bkv_tile = min(topk, 256 if use_wide_bkv else 128)

    pipelined_io_bytes = 3 * (
        2 * batch_size * num_q_heads * head_dim * q_elem_bytes
    )
    swa_lm_bytes = (
        (2 * 2 * batch_size * num_l_heads * 4)
        if swa_lm_pipelined
        else (2 * padded_tokens * num_l_heads * 4)
    )
    packed_q_bytes = 2 * 8 * topk * 4
    scratch_fixed_bytes = (
        (4 * bkv_tile * 256 * 4)
        + (num_q_heads * (head_dim + 256) * 4)
        + 64 * 1024
    )
    cache_vmem_budget = effective_vmem_limit - (
        pipelined_io_bytes
        + swa_lm_bytes
        + packed_q_bytes
        + scratch_fixed_bytes
        + 4 * 1024 * 1024
    )

    dequant_cache_bytes = align_to(total_seq_tokens, 8) * 256 * 4 + (
        4 * page_size * 128 * 4
    )
    quant_cache_bytes = total_seq_pages * (page_size + page_size // 4) * 128 * 4
    seq_pages_vmem = (
        2 * batch_size * idx_rows_bytes_per_tok
        + 4 * page_size * 128 * 4
        + align_to(pages_per_seq * 2, 8) * 8 * 128 * 4
    )
    est_seq_pages = pages_per_seq - 2 if pages_per_seq > 2 else pages_per_seq
    can_use_seq_pages = (
        can_use_count_mxu
        and page_size == 256
        and pages_per_seq <= 16
        and 2 * est_seq_pages * page_size <= 3 * topk
        and seq_pages_vmem <= cache_vmem_budget
    )

    if has_kv_reuse and dequant_cache_bytes <= cache_vmem_budget:
      kv_cache_mode = "dequant_vmem"
    elif has_kv_reuse and quant_cache_bytes <= cache_vmem_budget:
      kv_cache_mode = "quant_vmem"
    elif can_use_seq_pages:
      kv_cache_mode = "seq_pages"
      bkv_tile = 256
    else:
      kv_cache_mode = "hbm"

  # ---- Mode-specific kernel inputs. ----
  q_in = _pad_rows(q, padded_tokens)
  swa_acc_in = _pad_rows(swa_accumution, padded_tokens)
  swa_l_in = _pad_rows(swa_l, padded_tokens)
  swa_m_in = _pad_rows(swa_m, padded_tokens)

  tokens_per_seq = cu_q_lens[1:] - cu_q_lens[:-1]
  seq_ids_segment = jnp.repeat(
      jnp.arange(max_num_seqs, dtype=jnp.int32),
      tokens_per_seq,
      total_repeat_length=max_num_tokens,
  )
  num_valid_tokens = cu_q_lens[distribution[2]]
  is_padding = topk_indices == -1

  unused_smem = jnp.zeros((1,), jnp.int32)
  kv_lens_arg = seq_ids_arg = active_pages_arg = unused_smem
  page_indices_arg = page_indices
  active_seq_pages = jnp.int32(0)
  active_kv_tiles = jnp.int32(0)
  padded_num_g = 8
  gather_indices_arg = gather_indices_spec = None
  packed_q_arg = packed_q_spec = None
  idx_rows_arg = idx_rows_spec = None

  if kv_cache_mode in ("dense_vmem", "seq_pages"):
    is_invalid = is_padding | (
        jnp.arange(max_num_tokens, dtype=jnp.int32)[:, None] >= num_valid_tokens
    )
    seq_tok_idx = jnp.clip(
        topk_indices // page_size, 0, pages_per_seq - 1
    ) * page_size + (topk_indices % page_size)
    if kv_cache_mode == "dense_vmem":
      logical_idx = jnp.where(
          is_invalid,
          -1,
          seq_ids_segment[:, None] * (pages_per_seq * page_size) + seq_tok_idx,
      )
      max_dense_idx = jnp.max(logical_idx)
      active_kv_tiles = jnp.where(
          max_dense_idx >= 0,
          jnp.minimum(padded_dense_tokens // 256, (max_dense_idx // 256) + 1),
          0,
      )
      active_seq_pages = jnp.where(
          max_dense_idx >= 0,
          jnp.minimum(
              total_seq_pages, cdiv(active_kv_tiles * 256, page_size)
          ),
          0,
      )
      padded_num_g = dense_num_g
    else:
      logical_idx = jnp.where(is_invalid, -1, seq_tok_idx)
      max_seq_tok = jnp.max(logical_idx, axis=-1)
      active_pages_per_tok = jnp.where(
          max_seq_tok >= 0,
          jnp.minimum(pages_per_seq, (max_seq_tok // page_size) + 1),
          0,
      )
      seq_ids_arg = _pad_rows(seq_ids_segment, padded_tokens)
      active_pages_arg = _pad_rows(active_pages_per_tok, padded_tokens)
      padded_num_g = align_to(pages_per_seq * 2, 8)

    idx_rows_arg = _pad_rows(logical_idx, padded_tokens, value=-1).reshape(
        padded_tokens, topk // 128, 128
    )
    idx_rows_spec = pl.BlockSpec(
        (batch_size, topk // 128, 128),
        lambda i, *_: (i, 0, 0),
        memory_space=pltpu.VMEM,
    )
  else:
    # 104729 and 15485863 are large primes that scatter the gather indices of
    # "-1" padding slots to avoid gather memory access hotspotting.
    flat_element_index = jnp.arange(
        max_num_tokens * topk, dtype=jnp.int32
    ).reshape(max_num_tokens, topk)
    if kv_cache_mode in ("dequant_vmem", "quant_vmem"):
      active_seq_pages = jnp.clip(distribution[2], 0, max_num_seqs) * (
          pages_per_seq
      )
      active_seq_tokens = jnp.maximum(1, active_seq_pages * page_size)
      scattered_idx = (flat_element_index * 104729) % active_seq_tokens
      logical_idx = seq_ids_segment[:, None] * (
          pages_per_seq * page_size
      ) + jnp.clip(topk_indices, 0, pages_per_seq * page_size - 1)
      gather_indices_2d = jnp.where(is_padding, scattered_idx, logical_idx)
      token_offset = gather_indices_2d % page_size
    else:
      seq_page_ids = topk_indices // page_size
      token_offset = topk_indices % page_size
      page_ids = gather_page_ids(
          page_indices, seq_page_ids, seq_ids_segment, max_num_seqs
      )
      scattered_page_ids = (flat_element_index * 104729) % total_num_pages
      scattered_token_offset = (flat_element_index * 15485863) % page_size
      page_ids = jnp.where(is_padding, scattered_page_ids, page_ids)
      token_offset = jnp.where(is_padding, scattered_token_offset, token_offset)
      gather_indices_2d = page_ids * page_size + token_offset
      page_indices_arg = unused_smem

    kv_lens_arg = _pad_rows(jnp.sum(topk_indices != -1, axis=-1), padded_tokens)
    gather_indices_2d = _pad_rows(gather_indices_2d, padded_tokens)

    if kv_cache_mode != "dequant_vmem":
      # Packs each token's in-row RoPE slot (token_offset % 4) as 2 bits.
      token_offset = _pad_rows(token_offset, padded_tokens)
      q_shifts = 2 * jnp.arange(batch_size, dtype=jnp.int32)[:, None]
      packed_q_1d = jnp.sum(
          (token_offset.reshape(num_batches, batch_size, topk) & 3) << q_shifts,
          axis=1,
      )
      packed_q_arg = jnp.broadcast_to(
          packed_q_1d[:, None, :], (num_batches, 8, topk)
      )
      packed_q_spec = pl.BlockSpec(
          (1, 8, topk), lambda i, *_: (i, 0, 0), memory_space=pltpu.VMEM
      )

    gather_block_len = batch_size * topk
    gather_indices_arg = gather_indices_2d.reshape(
        num_batches, 1, gather_block_len
    )
    gather_indices_spec = pl.BlockSpec(
        (None, None, gather_block_len),
        lambda i, *_: (i, 0, 0),
        memory_space=pltpu.SMEM,
    )

  if swa_lm_pipelined:
    swa_lm_spec = pl.BlockSpec(
        (batch_size, num_l_heads),
        lambda i, *_: (i, 0),
        memory_space=pltpu.VMEM,
    )
  else:
    swa_lm_spec = pl.BlockSpec(memory_space=pltpu.VMEM)

  # ---- Mode-specific scratch. ----
  bkv_a_x4 = bkv_b_x4 = None
  vmem_cache_a = vmem_cache_b = None
  stage_nope_x2 = stage_rope_x2 = None
  c_vmem = s_scratch = p_scratch = None
  state_bs = 1

  if kv_cache_mode in ("dense_vmem", "seq_pages", "dequant_vmem"):
    stage_nope_x2 = pltpu.VMEM((2, page_size, 128), jnp.int32)
    stage_rope_x2 = pltpu.VMEM((2, page_size // 4, 128), jnp.int32)
  if kv_cache_mode in ("quant_vmem", "hbm"):
    bkv_a_x4 = pltpu.VMEM((4, bkv_tile, 128), jnp.int32)
    bkv_b_x4 = pltpu.VMEM((4, bkv_tile, 128), jnp.int32)

  if kv_cache_mode == "dense_vmem":
    vmem_cache_a = pltpu.VMEM((padded_dense_tokens, head_dim), jnp.bfloat16)
    c_vmem = pltpu.VMEM((batch_size, padded_num_g, 8, 128), jnp.float32)
    s_scratch = pltpu.VMEM((batch_size, num_q_heads, 256), jnp.float32)
    p_scratch = pltpu.VMEM((batch_size, num_q_heads, 256), q.dtype)
    state_bs = batch_size
  elif kv_cache_mode == "seq_pages":
    c_vmem = pltpu.VMEM((1, padded_num_g, 8, 128), jnp.float32)
  elif kv_cache_mode == "dequant_vmem":
    padded_seq_tokens = align_to(total_seq_tokens, 8)
    bkv_a_x4 = pltpu.VMEM((4, 2 * bkv_tile, 128), jnp.int32)
    vmem_cache_a = pltpu.VMEM((1, 2 * padded_seq_tokens, 128), jnp.int32)
  elif kv_cache_mode == "quant_vmem":
    vmem_cache_a = pltpu.VMEM((total_seq_pages, page_size, 128), jnp.int32)
    vmem_cache_b = pltpu.VMEM((total_seq_pages, page_size // 4, 128), jnp.int32)

  scratch_shapes = [
      bkv_a_x4,
      bkv_b_x4,
      vmem_cache_a,
      vmem_cache_b,
      stage_nope_x2,
      stage_rope_x2,
      c_vmem,
      s_scratch,
      p_scratch,
      pltpu.VMEM((state_bs, num_q_heads, head_dim), jnp.float32),
      pltpu.VMEM((state_bs, num_q_heads, 128), jnp.float32),
      pltpu.VMEM((state_bs, num_q_heads, 128), jnp.float32),
      pltpu.SemaphoreType.DMA((4, 4)),
  ]

  scalar_prefetches = (
      kv_lens_arg,
      jnp.array(
          [num_valid_tokens, active_seq_pages, active_kv_tiles], jnp.int32
      ),
      page_indices_arg,
      seq_ids_arg,
      active_pages_arg,
  )
  in_specs = [
      pl.BlockSpec(memory_space=pltpu.VMEM),  # attention_sinks
      pl.BlockSpec(
          (batch_size, num_q_heads, head_dim),
          lambda i, *_: (i, 0, 0),
          memory_space=pltpu.VMEM,
      ),  # q
      pl.BlockSpec(memory_space=pltpu.HBM),  # cache_kv_nope
      pl.BlockSpec(memory_space=pltpu.HBM),  # cache_kv_rope
      gather_indices_spec,
      packed_q_spec,
      idx_rows_spec,
      pl.BlockSpec(
          (batch_size, num_q_heads, head_dim),
          lambda i, *_: (i, 0, 0),
          memory_space=pltpu.VMEM,
      ),  # swa_accumution
      swa_lm_spec,  # swa_l
      swa_lm_spec,  # swa_m
  ]
  out_specs = pl.BlockSpec(
      (batch_size, num_q_heads, head_dim),
      lambda i, *_: (i, 0, 0),
      memory_space=pltpu.VMEM,
  )
  grid = (
      jnp.clip(cdiv(num_valid_tokens, batch_size), 1, num_batches),
  )
  can_flatten_kv = page_size % (4 * num_sublanes) == 0
  scope_name = (
      f"SparseMLA-TCGather-{kv_cache_mode}-p_{topk}-t_{bkv_tile}"
      f"-bz_{batch_size}"
  )
  out = jax.named_scope(scope_name)(
      pl.pallas_call(
          functools.partial(
              _tc_gather_attention_kernel,
              sm_scale=sm_scale,
              batch_size=batch_size,
              topk=topk,
              bkv_tile=bkv_tile,
              page_size=page_size,
              pages_per_seq=pages_per_seq,
              max_num_seqs=max_num_seqs,
              num_g=padded_num_g,
              can_flatten_kv=can_flatten_kv,
              kv_cache_mode=kv_cache_mode,
              swa_lm_pipelined=swa_lm_pipelined,
          ),
          grid_spec=pltpu.PrefetchScalarGridSpec(
              num_scalar_prefetch=len(scalar_prefetches),
              in_specs=in_specs,
              out_specs=out_specs,
              grid=grid,
              scratch_shapes=scratch_shapes,
          ),
          compiler_params=pltpu.CompilerParams(
              dimension_semantics=("arbitrary",),
              vmem_limit_bytes=effective_vmem_limit,
              disable_bounds_checks=True,
          ),
          interpret=_INTERPRET,
          out_shape=jax.ShapeDtypeStruct(shape=q_in.shape, dtype=q_in.dtype),
          input_output_aliases={
              len(scalar_prefetches) + 1: 0,  # Alias output activation with q
          },
          name=scope_name,
      )
  )(
      *scalar_prefetches,
      attention_sinks,
      q_in,
      cache_kv_nope,
      cache_kv_rope,
      gather_indices_arg,
      packed_q_arg,
      idx_rows_arg,
      swa_acc_in,
      swa_l_in,
      swa_m_in,
  )
  return prepare_outputs(
      out[:max_num_tokens], actual_num_q_heads, actual_head_dim
  )




# Shipped SparseCore path for low-reuse gathers.
DEFAULT_VMEM_LIMIT_BYTES = 64 * 1024 * 1024
# Upper bound on `num_streams`. Larger values hang the kernel on TPU7x.
MAX_NUM_STREAMS = 4


def _sc_gather_kernel(
    nope_in_hbm_ref,
    rope_in_hbm_ref,
    indices_hbm_ref,
    valid_indices_ref,
    nope_out_hbm_ref,
    rope_out_hbm_ref,
    nope_sem,
    *,
    core_axis_name: str,
    subcore_axis_name: str,
    num_row_subchunks: int,
    num_streams: int,
    top_k: int,
):
  tpu_info = pltpu.get_tpu_info()
  sc_info = tpu_info.sparse_core
  assert sc_info is not None
  num_simd_lanes = sc_info.num_lanes
  num_cores = jax.lax.axis_size((core_axis_name, subcore_axis_name))
  row_subchunk_size = num_simd_lanes
  row_chunk_size = row_subchunk_size * num_row_subchunks
  block_size = row_chunk_size * num_cores
  num_blocks = pl.cdiv(indices_hbm_ref.shape[0], block_size)

  core_index = lax.axis_index((core_axis_name, subcore_axis_name))

  nope_in_cols = nope_in_hbm_ref.shape[1]
  rope_in_cols = rope_in_hbm_ref.shape[1]
  # A `bf16[n, 64]` output is tiled to 128 lanes, so XLA pads it and it
  # costs twice its own bytes -- on this kernel's write and on the
  # consumer's read. The output is 128 lanes wide instead, pairing entry `i`
  # of each `top_k`-entry period with entry `i + top_k // 2`, which the
  # consumer splits apart with a lane slice and a row concatenate.
  rope_out_cols = rope_out_hbm_ref.shape[1] // 2

  def process_rope(gather_ref, out_ref, out_row_base=0):
    # bf16 output rows 2t and 2t + 1 are the low and high halves of int32
    # row t, so each output word pairs one rope value of an even entry
    # with the same value of the next entry. A cache rope word k holds
    # values k (low) and k + 32 (high).
    for t in range(num_simd_lanes // 2):
      even = gather_ref[pl.ds(2 * t, 1), :]
      odd = gather_ref[pl.ds(2 * t + 1, 1), :]
      row = pl.ds(out_row_base + t, 1)
      out_ref[row, pl.ds(0, rope_in_cols)] = jnp.bitwise_or(
          jnp.bitwise_and(even, 0xFFFF), jnp.left_shift(odd, 16)
      )
      out_ref[row, pl.ds(rope_in_cols, rope_in_cols)] = jnp.bitwise_or(
          lax.shift_right_logical(even, 16),
          jnp.bitwise_and(odd, jnp.int32(-65536)),  # 0xFFFF0000
      )

  def outer_pipeline(outer_step, idx_ref, valid_ref):
    valid_indices = valid_ref[pl.ds(0, row_subchunk_size)][0]
    b = outer_step.index[0]
    out_row_base = (b * num_cores + core_index) * num_row_subchunks

    # Subchunk handled by stream `s` at inner step `r`. `num_streams`
    # independent `pl.Indirect` gathers run concurrently per step, keeping
    # several gather DMAs in flight to raise effective read bandwidth. A
    # step's subchunks are consecutive, so they lie in one half of a
    # period.
    def subchunk(r, s):
      return r * num_streams + s

    def idx_window(r, s):
      return idx_ref[
          pl.ds(subchunk(r, s) * row_subchunk_size, row_subchunk_size)
      ]

    # int32 rows produced per stream in the rope output (2 tokens per row).
    rope_rows_per_stream = row_subchunk_size // 2

    def _body(inner_step, *refs):
      r = inner_step.index[0]
      nope_g = refs[0 * num_streams : 1 * num_streams]
      rope_g = refs[1 * num_streams : 2 * num_streams]
      rope_o = refs[2 * num_streams]

      # nope needs no vector work at all. The nope output keeps the
      # cache's raw per-token layout. The gathered row *is* the output
      # row.
      #
      # DMA the gather buffer straight to HBM rather than routing it
      # through a pipeline output buffer: staging it there costs a
      # VMEM->VMEM copy.
      nope_copies = []
      for s in range(num_streams):
        out_row = (out_row_base + subchunk(r, s)) * row_subchunk_size
        copy = pltpu.make_async_copy(
            nope_g[s],
            nope_out_hbm_ref.at[pl.ds(out_row, row_subchunk_size)],
            nope_sem.at[s],
        )
        copy.start()
        nope_copies.append(copy)

      for s in range(num_streams):
        process_rope(
            gather_ref=rope_g[s],
            out_ref=rope_o,
            out_row_base=s * rope_rows_per_stream,
        )

      # Wait for all nope DMAs to complete.
      for copy in nope_copies:
        copy.wait()

    # Multiple parallel `pl.Indirect` gathers hide random-access read
    # latency. The writes are contiguous and need no extra parallelism:
    # rope writes one block per step, and nope issues one DMA per stream
    # only because each stream has its own gather buffer.

    # nope: gather int32 row == index (1 int32 row per entry).
    nope_in_specs = tuple(
        pl.BlockSpec(
            (pl.Indirect(row_subchunk_size), nope_in_cols),
            lambda r, s=s: (idx_window(r, s), 0),
        )
        for s in range(num_streams)
    )
    # rope: gather the entry's own 32-word quarter row == index.
    rope_in_specs = tuple(
        pl.BlockSpec(
            (pl.Indirect(row_subchunk_size), rope_in_cols),
            lambda r, s=s: (idx_window(r, s), 0),
        )
        for s in range(num_streams)
    )

    # One rope output block per step, covering all `num_streams`
    # subchunks: a step in the first half of a period fills int32 lanes
    # [0, rope_out_cols) of its rows, a step in the second half lanes
    # [rope_out_cols, 2 * rope_out_cols) of the same rows.
    steps_per_half = top_k // 2 // (num_streams * row_subchunk_size)

    def rope_out_block(r):
      half, step = divmod(out_row_base // num_streams + r, steps_per_half)
      return (half // 2) * steps_per_half + step, half % 2

    rope_out_spec = pl.BlockSpec(
        (num_streams * rope_rows_per_stream, rope_out_cols), rope_out_block
    )
    core_start_idx = out_row_base * row_subchunk_size

    @pl.when(core_start_idx < valid_indices)
    def _run_gather():
      pltpu.emit_pipeline(
          _body,
          grid=(num_row_subchunks // num_streams,),
          in_specs=nope_in_specs + rope_in_specs,
          out_specs=(rope_out_spec,),
          _explicit_indices=True,
      )(
          *([nope_in_hbm_ref] * num_streams),
          *([rope_in_hbm_ref] * num_streams),
          rope_out_hbm_ref,
      )

  pltpu.emit_pipeline(
      outer_pipeline,
      grid=(num_blocks,),
      in_specs=(
          pl.BlockSpec(
              (row_chunk_size,),
              lambda b: (b * num_cores + core_index,),
          ),
          pl.BlockSpec(
              (row_subchunk_size,),
              lambda b: (0,),
          ),
      ),
      _explicit_indices=True,
  )(indices_hbm_ref, valid_indices_ref)


@functools.partial(jax.jit, static_argnames=("top_k", "num_streams"))
def _sc_csa_gather(
    nope_cache: jax.Array,
    rope_cache: jax.Array,
    indices: jax.Array,
    num_valid_indices: jax.Array | None = None,
    *,
    top_k: int = 1024,
    num_streams: int = 4,
) -> tuple[jax.Array, jax.Array]:
  """Fused SparseCore gather of the nope and rope caches.

  Args:
   nope_cache: (total_pages, page_size, 128) int32, one row per token: the (4,
     128) uint8 nope slab (see `reference`).
   rope_cache: (total_pages, page_size // 4, 128) int32, 32 words per token (see
     `reference`).
   indices: (N,) int32. Token indices into the caches; N a multiple of top_k.
   num_valid_indices: Optional (1,) or scalar int32. Number of valid indices to
     gather, a multiple of top_k. A subcore skips every top_k period that starts
     at or past this count, leaving those output rows unwritten.
   top_k: the consumer's row block (the attention kernel's top-k), a multiple of
     128. `rope_out` pairs entry i of a period with entry i + top_k // 2.
   num_streams: Number of independent `pl.Indirect` gathers issued per pipeline
     step, at most `MAX_NUM_STREAMS`. `top_k // 2` must be a multiple of
     `num_streams` times the number of SparseCore lanes.

  Returns:
   Both outputs are int32 with 128 lanes, which XLA lays out byte-for-byte
   like the uint8 / bf16 arrays they encode, so the consumer views them with
   a free `ref.bitcast`.
   nope_out: (N, 128) int32. Row i is entry i's (4, 128) uint8 nope slab.
   rope_out: (N // 4, 128) int32, i.e. (N // 2, 128) bf16 once bitcast.
    For i < top_k // 2, bf16 row `period * (top_k // 2) + i` holds entry
    i of that period in lanes 0:64 and entry i + top_k // 2 in lanes
    64:128 -- 128 lanes so XLA does not pad the buffer to twice its size.
    The consumer restores a period's (top_k, 64) from its
    (top_k // 2, 128) block `blk` with
    `jnp.concatenate([blk[:, :64], blk[:, 64:]], axis=0)`.
  """
  assert indices.ndim == 1, "Indices must be 1D."
  assert nope_cache.dtype == rope_cache.dtype, "Caches must share a dtype."
  assert nope_cache.dtype == jnp.int32, "Caches must be int32."
  assert nope_cache.shape[2] == 128
  assert rope_cache.shape[2] == 128

  # Free reshapes: a 128-lane int32 array's T(8,128) tiling is byte-identical
  # to row-major, and the kernel takes its operands untiled
  # (`use_tc_tiling_on_sc=False`), so token t's rope is words
  # [32 t, 32 t + 32).
  nope_cache = nope_cache.reshape(-1, 128)
  rope_cache = rope_cache.reshape(-1, 32)
  sc_info = pltpu.get_tpu_info().sparse_core
  assert sc_info is not None, "SparseCore info is missing."
  out_size = indices.size
  num_simd_lanes = sc_info.num_lanes
  num_cores = sc_info.num_cores * sc_info.num_subcores
  row_subchunk_size = num_simd_lanes

  if num_valid_indices is None:
    valid_indices = jnp.full((row_subchunk_size,), out_size, dtype=jnp.int32)
  else:
    valid_indices = jnp.full(
        (row_subchunk_size,), num_valid_indices, dtype=jnp.int32
    )

  # `num_streams` independent `pl.Indirect` gathers are issued per
  # pipeline step to keep multiple gather DMAs in flight.
  # See `outer_pipeline` for details.
  # More than `MAX_NUM_STREAMS` streams hangs the kernel on TPU7x.
  if not 0 < num_streams <= MAX_NUM_STREAMS:
    raise ValueError(
        f"num_streams must be in [1, {MAX_NUM_STREAMS}], got {num_streams}."
    )
  if (top_k // 2) % (num_streams * row_subchunk_size):
    raise ValueError(
        f"top_k // 2 ({top_k // 2}) must be a multiple of num_streams"
        f" ({num_streams}) times the SparseCore lane count"
        f" ({row_subchunk_size})."
    )
  assert out_size % top_k == 0
  num_row_subchunks = top_k // row_subchunk_size
  row_chunk_size = row_subchunk_size * num_row_subchunks
  block_size = row_chunk_size * num_cores
  out_pad_size = (
      (out_size + block_size - 1) // block_size
  ) * block_size - out_size
  if out_pad_size:
    # spread the padding to avoid hotspots
    num_tokens = nope_cache.shape[0]
    pad = (jnp.arange(out_pad_size, dtype=indices.dtype) * 104729) % num_tokens
    indices = jnp.concatenate([indices, pad])
  vector_mesh = plsc.VectorSubcoreMesh(
      num_cores=sc_info.num_cores,
      num_subcores=sc_info.num_subcores,
      core_axis_name="core",
      subcore_axis_name="subcore",
  )
  nope_out, rope_out = pl.kernel(
      functools.partial(
          _sc_gather_kernel,
          core_axis_name=vector_mesh.core_axis_name,
          subcore_axis_name=vector_mesh.subcore_axis_name,
          num_row_subchunks=num_row_subchunks,
          num_streams=num_streams,
          top_k=top_k,
      ),
      out_type=(
          jax.ShapeDtypeStruct(
              (out_size + out_pad_size, 128), jnp.int32
          ),
          jax.ShapeDtypeStruct(
              ((out_size + out_pad_size) // 4, 128),
              jnp.int32,
          ),
      ),
      # One DMA semaphore per stream for the direct nope gather-buffer -> HBM
      # copies issued in `main_kernel`.
      scratch_types=(pltpu.SemaphoreType.DMA((num_streams,)),),
      compiler_params=pltpu.CompilerParams(
          use_tc_tiling_on_sc=False,
          needs_layout_passes=True,
          disable_bounds_checks=True,
      ),
      mesh=vector_mesh,
      name="sc_csa_gather",
  )(nope_cache, rope_cache, indices, valid_indices)
  return nope_out[:out_size], rope_out[: out_size // 4]

def _attention_kernel(
    # Prefetch
    kv_lens_ref,  # [max_num_tokens]
    start_end_seq_idx_ref,  # [3] (start_seq_idx, end_seq_idx, num_valid_tokens)
    sem_ids_ref,  # [2] (bi_sem_idx, bo_sem_idx)
    bo_ids_ref,  # [2] seq_idx_start of the in-flight bo DMA per bo sem
    # Input
    attention_sinks_ref,  # float32[num_q_heads]
    q_hbm_ref,  # [max_num_tokens, num_q_heads, head_dim]
    cache_kv_nope_hbm_ref,  # int32[chunk_size, topk, 128]
    cache_kv_rope_hbm_ref,  # int32[chunk_size, topk // 4, 128]
    swa_accumution_hbm_ref,  # [max_num_tokens, num_q_heads, head_dim]
    swa_l_hbm_ref,  # [max_num_tokens, num_l_heads]
    swa_m_hbm_ref,  # [max_num_tokens, num_l_heads]
    # Output
    o_hbm_ref,  # [max_num_tokens, num_q_heads, head_dim]
    # Scratch
    bkv_nope_x2_ref,  # [2, batch_size, topk, 128]
    bkv_rope_x2_ref,  # [2, batch_size, topk // 2, 128]
    bq_x2_ref,  # [2, batch_size, num_q_heads, head_dim]
    bo_x2_ref,  # [2, batch_size, num_q_heads, head_dim]
    bl_x2_ref,  # [2, batch_size, num_l_heads]
    bm_x2_ref,  # [2, batch_size, num_l_heads]
    swa_acc_x2_ref,  # [2, batch_size, num_q_heads, head_dim]
    sems,  # [7, 2]
    *,
    sm_scale: float,
    batch_size: int = 1,
):
  assert q_hbm_ref.shape == o_hbm_ref.shape

  num_tokens, num_q_heads, head_dim = q_hbm_ref.shape
  assert kv_lens_ref.shape[0] == num_tokens
  # csa_gather emits int32 words; cache_kv_rope encodes bf16 rope rows
  # [.., topk // 2, 128] (two top-k entries per row), a free bitcast.
  cache_kv_rope_hbm_ref = cache_kv_rope_hbm_ref.bitcast(jnp.bfloat16)
  bkv_sz = cache_kv_rope_hbm_ref.shape[1] * 2

  q_dtype = q_hbm_ref.dtype
  q_packing = get_dtype_packing(q_dtype)
  # Validate against the KV dtype.
  assert o_hbm_ref.dtype == q_dtype

  assert head_dim % 128 == 0
  assert num_q_heads % q_packing == 0

  start_seq_idx = start_end_seq_idx_ref[0]
  end_seq_idx = start_end_seq_idx_ref[1]
  num_valid_tokens = start_end_seq_idx_ref[2]

  batch_start_seq_idx = start_seq_idx + pl.program_id(0) * batch_size
  batch_end_seq_idx = batch_start_seq_idx + batch_size - 1

  def flash_attention_step1_qk_softmax(
      q,  # [bq_sz * num_q_heads, head_dim]
      kv,  # [bkv_sz, head_dim] <- Correspond to data from bkv_*_x2_ref
      kv_len,  # scalar
      swa_m,  # [bq_sz * num_q_heads],
      swa_l,  # [bq_sz * num_q_heads],
      attention_sinks,  # [num_q_heads]
      masked,
  ):
    assert len(q.shape) == 2
    assert len(kv.shape) == 2
    assert q.shape[0] % num_q_heads == 0
    assert q.shape[1] == head_dim
    assert kv.shape == (bkv_sz, head_dim)

    # Follow FlashAttention-2 forward pass.
    s = jnp.einsum("nd,md->nm", q, kv, preferred_element_type=jnp.float32)
    s *= sm_scale
    if masked:
      k_span = lax.broadcasted_iota(jnp.int32, s.shape, 1)
      s = jnp.where(k_span < kv_len, s, jnp.finfo(s.dtype).min)

    s_rowmax = jnp.max(s, axis=1, keepdims=True)
    m_prev = swa_m
    m_curr = jnp.maximum(m_prev, s_rowmax)
    p = jnp.exp(s - m_curr)
    exp_m_diff = jnp.exp(m_prev - m_curr)
    p_rowsum = jnp.sum(p, axis=1, keepdims=True)
    l_prev = swa_l
    l_curr = exp_m_diff * l_prev + p_rowsum
    exp_attention_sinks = jnp.exp(attention_sinks - m_curr)
    l_total = l_curr + exp_attention_sinks

    return p, exp_m_diff, l_total

  def flash_attention_step2_pv(
      p,
      kv,
      exp_m_diff,
      swa_acc,
      l_total,
  ):
    pv = jnp.einsum("nm,md->nd", p, kv, preferred_element_type=jnp.float32)

    o_prev = swa_acc
    acc = exp_m_diff * o_prev + pv
    out = (
        lax.div(acc, l_total)
        if q_dtype == jnp.float32
        else (acc * pltpu.reciprocal(l_total, approx=True)).astype(q_dtype)
    )
    return out

  def _async_copy(src, dst, sem, wait):
    cp = pltpu.make_async_copy(src, dst, sem)
    if wait:
      cp.wait()
    else:
      cp.start()

  def _fetch_bkv_batch(seq_idx_start, bkv_sem_idx, *, wait=False):
    sem_nope = sems.at[0, bkv_sem_idx]
    sem_rope = sems.at[6, bkv_sem_idx]

    bkv_nope_vmem_ref = bkv_nope_x2_ref.at[bkv_sem_idx]
    bkv_rope_vmem_ref = bkv_rope_x2_ref.at[bkv_sem_idx]

    # The index into cache_kv_hbm_ref should be relative to the current
    # chunk.
    page_idx_start = seq_idx_start - start_seq_idx
    if wait:
      _async_copy(
          src=bkv_nope_vmem_ref, dst=bkv_nope_vmem_ref, sem=sem_nope, wait=True
      )
      _async_copy(
          src=bkv_rope_vmem_ref, dst=bkv_rope_vmem_ref, sem=sem_rope, wait=True
      )
    else:
      _async_copy(
          cache_kv_nope_hbm_ref.at[pl.ds(page_idx_start, batch_size)],
          bkv_nope_vmem_ref,
          sem_nope,
          wait,
      )
      _async_copy(
          cache_kv_rope_hbm_ref.at[pl.ds(page_idx_start, batch_size)],
          bkv_rope_vmem_ref,
          sem_rope,
          wait,
      )

  def _fetch_bq_batch(seq_idx_start, bq_sem_idx, *, wait=False):
    sem = sems.at[1, bq_sem_idx]
    bq_vmem_ref = bq_x2_ref.at[bq_sem_idx, :]

    if not wait:
      _async_copy(
          q_hbm_ref.at[pl.ds(seq_idx_start, batch_size)],
          bq_vmem_ref,
          sem,
          wait,
      )
    else:
      _async_copy(src=bq_vmem_ref, dst=bq_vmem_ref, sem=sem, wait=True)

  def _send_bo_batch(seq_idx_start, bo_sem_idx, *, wait=False):
    sem = sems.at[2, bo_sem_idx]
    sz = jnp.clip(num_valid_tokens - seq_idx_start, 1, batch_size)
    vmem_ref = bo_x2_ref.at[bo_sem_idx, pl.ds(0, sz)]

    if not wait:
      # Remember where this DMA started so its wait can rebuild the same
      # `sz`; a mismatch here deadlocks on the DMA semaphore.
      bo_ids_ref[bo_sem_idx] = seq_idx_start
      _async_copy(
          vmem_ref,
          o_hbm_ref.at[pl.ds(seq_idx_start, sz)],
          sem,
          wait,
      )
    else:
      _async_copy(src=vmem_ref, dst=vmem_ref, sem=sem, wait=True)

  def _fetch_swa_batch(seq_idx_start, bq_sem_idx, *, wait=False):
    sem_acc = sems.at[3, bq_sem_idx]
    sem_l = sems.at[4, bq_sem_idx]
    sem_m = sems.at[5, bq_sem_idx]

    if not wait:
      _async_copy(
          swa_accumution_hbm_ref.at[pl.ds(seq_idx_start, batch_size)],
          swa_acc_x2_ref.at[bq_sem_idx, :],
          sem_acc,
          wait=False,
      )
      _async_copy(
          swa_l_hbm_ref.at[pl.ds(seq_idx_start, batch_size)],
          bl_x2_ref.at[bq_sem_idx, :],
          sem_l,
          wait=False,
      )
      _async_copy(
          swa_m_hbm_ref.at[pl.ds(seq_idx_start, batch_size)],
          bm_x2_ref.at[bq_sem_idx, :],
          sem_m,
          wait=False,
      )

    else:
      dst_acc = swa_acc_x2_ref.at[bq_sem_idx, :]
      _async_copy(src=dst_acc, dst=dst_acc, sem=sem_acc, wait=True)

      dst_l = bl_x2_ref.at[bq_sem_idx, :]
      _async_copy(src=dst_l, dst=dst_l, sem=sem_l, wait=True)

      dst_m = bm_x2_ref.at[bq_sem_idx, :]
      _async_copy(src=dst_m, dst=dst_m, sem=sem_m, wait=True)

  def start_fetch_bkv_batch(seq_idx_start, bkv_sem_idx):
    return _fetch_bkv_batch(seq_idx_start, bkv_sem_idx)

  def wait_fetch_bkv_batch(seq_idx_start, bkv_sem_idx):
    return _fetch_bkv_batch(seq_idx_start, bkv_sem_idx, wait=True)

  def start_fetch_bq_batch(seq_idx_start, bq_sem_idx):
    return _fetch_bq_batch(seq_idx_start, bq_sem_idx)

  def wait_fetch_bq_batch(seq_idx_start, bq_sem_idx):
    return _fetch_bq_batch(seq_idx_start, bq_sem_idx, wait=True)

  def start_fetch_swa_batch(seq_idx_start, bq_sem_idx):
    return _fetch_swa_batch(seq_idx_start, bq_sem_idx)

  def wait_fetch_swa_batch(seq_idx_start, bq_sem_idx):
    return _fetch_swa_batch(seq_idx_start, bq_sem_idx, wait=True)

  def start_send_bo_batch(seq_idx_start, bo_sem_idx):
    return _send_bo_batch(seq_idx_start, bo_sem_idx)

  def wait_send_bo_batch(bo_sem_idx):
    # `sz` must match the started DMA exactly, so recover its
    # seq_idx_start rather than using the current step's.
    old_seq_idx_start = bo_ids_ref[bo_sem_idx]

    @pl.when(old_seq_idx_start >= 0)
    def _():
      _send_bo_batch(old_seq_idx_start, bo_sem_idx, wait=True)

  def load_bq(bq_sem_idx, batch_idx):
    q = bq_x2_ref.at[bq_sem_idx, batch_idx][...]
    return q

  def load_bkv(bkv_sem_idx, batch_idx, masked):
    words = bkv_nope_x2_ref.at[bkv_sem_idx, batch_idx][...]
    bkv_nope = dequant_dsv4_fp8(words)

    # The gathered rope block is [bkv_sz // 2, 2 * rope_dim]: entry i in
    # lanes 0:rope_dim, entry i + bkv_sz // 2 in the upper half (see
    # csa_gather). Mosaic has no [m, 2n] -> [2m, n] shape cast, but the
    # lane slice + row concatenate below is one lane rotate per vreg.
    bkv_rope = bkv_rope_x2_ref.at[bkv_sem_idx, batch_idx][...]
    bkv_rope = bkv_rope.reshape(bkv_sz // 2, -1)
    rope_dim = bkv_rope.shape[-1] // 2
    bkv_rope = jnp.concatenate(
        [bkv_rope[:, :rope_dim], bkv_rope[:, rope_dim:]], axis=0
    )
    bkv = jnp.concatenate([bkv_nope, bkv_rope], axis=-1)

    # In vLLM, multiple caches may overlay on the same KV Tensor. For example,
    # compressor state cache write data in bfloat16 / float32 format, certain
    # byte pattern are interpreted as NaN in FP8, e.g. float8_e8m0fnu byte 0xFF
    # decodes to NaN.
    # We need to mask out the data by the actual kv_len to avoid NaN propagting
    # to the downstream computation.
    if masked:
      kv_len = kv_lens_ref[batch_start_seq_idx + batch_idx]
      k_span = lax.broadcasted_iota(jnp.int32, bkv.shape, 0)
      bkv = jnp.where(k_span < kv_len, bkv, 0)
    return bkv

  def load_swa_output(bq_sem_idx, batch_idx):
    swa_acc = swa_acc_x2_ref[bq_sem_idx, batch_idx, ...]
    swa_l = bl_x2_ref[bq_sem_idx, batch_idx, :num_q_heads][..., None]
    swa_m = bm_x2_ref[bq_sem_idx, batch_idx, :num_q_heads][..., None]
    return swa_acc, swa_l, swa_m

  def process(masked):
    def get_next_seq_ids(seq_idx, bi_sem_idx):
      next_seq_idx = seq_idx + batch_size
      next_bi_sem_idx = lax.select(bi_sem_idx == 0, 1, 0)
      return next_seq_idx, next_bi_sem_idx

    bi_sem_idx = sem_ids_ref[0]
    next_seq_idx, next_bi_sem_idx = get_next_seq_ids(
        batch_start_seq_idx, bi_sem_idx
    )

    # Prefetch next seq
    @pl.when(next_seq_idx < end_seq_idx)
    def prefetch_next_seq():
      sem_ids_ref[0] = next_bi_sem_idx
      start_fetch_bq_batch(next_seq_idx, next_bi_sem_idx)
      start_fetch_swa_batch(next_seq_idx, next_bi_sem_idx)
      start_fetch_bkv_batch(next_seq_idx, next_bi_sem_idx)

    bo_sem_idx = sem_ids_ref[1]
    sem_ids_ref[1] = lax.select(bo_sem_idx == 0, 1, 0)
    attention_sinks = attention_sinks_ref[...][..., None]

    prev_p = None
    prev_bkv = None
    prev_exp_m_diff = None
    prev_l = None
    prev_swa_acc = None
    prev_out = None

    # Wait for cur blocks if not ready yet
    wait_fetch_bq_batch(batch_start_seq_idx, bi_sem_idx)
    wait_fetch_swa_batch(batch_start_seq_idx, bi_sem_idx)
    wait_fetch_bkv_batch(batch_start_seq_idx, bi_sem_idx)

    @pl.when(pl.program_id(0) >= 2)
    def _wait_send():
      wait_send_bo_batch(bo_sem_idx)

    for batch_idx in range(batch_size):
      bkv = load_bkv(bi_sem_idx, batch_idx, masked)
      bq = load_bq(bi_sem_idx, batch_idx)

      if prev_out is not None:
        # Artificial dependency to force MXU/VPU interleaving by limiting
        # LLO's QK runahead
        # We use jnp.where to prevent XLA from optimizing the dependency away.
        # prev_out won't be inf in practice.
        bq = jnp.where(prev_out == jnp.inf, prev_out, bq)

      swa_acc, swa_l, swa_m = load_swa_output(bi_sem_idx, batch_idx)

      p, exp_m_diff, l_total = flash_attention_step1_qk_softmax(
          bq,
          bkv,
          kv_lens_ref[batch_start_seq_idx + batch_idx],
          swa_m,
          swa_l,
          attention_sinks,
          masked,
      )

      if prev_p is not None:
        assert prev_bkv is not None
        assert prev_exp_m_diff is not None
        assert prev_l is not None
        out = flash_attention_step2_pv(
            prev_p,
            prev_bkv,
            prev_exp_m_diff,
            prev_swa_acc,
            prev_l,
        )

        # Store output from acc to bo.
        bo_x2_ref.at[bo_sem_idx, batch_idx - 1][...] = out
        prev_out = out

      prev_p = p
      prev_bkv = bkv
      prev_exp_m_diff = exp_m_diff
      prev_l = l_total
      prev_swa_acc = swa_acc

    # end of pipelining loop
    out = flash_attention_step2_pv(
        prev_p, prev_bkv, prev_exp_m_diff, prev_swa_acc, prev_l
    )
    bo_x2_ref.at[bo_sem_idx, batch_size - 1][...] = out
    start_send_bo_batch(batch_start_seq_idx, bo_sem_idx)

  ### ------- Kernel start ------- ###

  @pl.when(batch_start_seq_idx == start_seq_idx)
  def prologue():
    start_fetch_bq_batch(batch_start_seq_idx, 0)
    start_fetch_swa_batch(batch_start_seq_idx, 0)
    start_fetch_bkv_batch(batch_start_seq_idx, 0)

  # Every row past a token's kv_len is masked out of both the keys and the
  # scores. Long contexts fill all bkv_sz top-k slots, so a batch whose tokens
  # all do skips both masks, which are identities there (~15% of the bundles).
  all_full = kv_lens_ref[batch_start_seq_idx] >= bkv_sz
  for batch_idx in range(1, batch_size):
    all_full = jnp.logical_and(
        all_full, kv_lens_ref[batch_start_seq_idx + batch_idx] >= bkv_sz
    )

  @pl.when(all_full)
  def _process_full():
    process(masked=False)

  @pl.when(jnp.logical_not(all_full))
  def _process_masked():
    process(masked=True)

  @pl.when(batch_end_seq_idx == end_seq_idx - 1)
  def epilogue():
    wait_send_bo_batch(0)

    @pl.when(pl.num_programs(0) >= 2)
    def _wait_1():
      wait_send_bo_batch(1)

  ### ------- Kernel end ------- ###



@functools.partial(
    jax.jit,
    static_argnames=(
        "sm_scale",
        "attention_kernel_batch_size",
        "gather_and_attention_chunk_size",
        "vmem_limit_bytes",
    ),
)
def _sc_sparse_mla(
    q: jax.Array,  # [max_num_tokens, actual_num_q_heads, head_dim]
    cache_kv_nope: jax.Array,  # int32[total_num_pages, page_size, 128]
    cache_kv_rope: jax.Array,  # int32[total_num_pages, page_size // 4, 128]
    topk_indices: jax.Array,  # i32[max_num_tokens, csa_topk]
    page_indices: jax.Array,  # i32[max_num_seqs * pages_per_seq]
    cu_q_lens: jax.Array,  # i32[max_num_seqs + 1]
    distribution: jax.Array,  # i32[3]
    attention_sinks: jax.Array,  # float32[actual_num_q_heads]
    swa_accumution: jax.Array,  # bf16[max_num_tokens, num_q_heads, head_dim]
    swa_l: jax.Array,  # float32[max_num_tokens, num_q_heads]
    swa_m: jax.Array,  # float32[max_num_tokens, num_q_heads]
    *,
    sm_scale: float = 1.0,
    # Kernel optimization params.
    gather_and_attention_chunk_size: int = 128,
    attention_kernel_batch_size: int = 16,
    vmem_limit_bytes: int | None = DEFAULT_VMEM_LIMIT_BYTES,
) -> jax.Array:
  """MLA Ragged paged attention that supports mixed prefill and decode.

  Args:
    q: concatenated all sequences' queries.
    cache_kv_nope: the current kv cache for nope, one row per token (see
      `csa_cache_layout`).
    cache_kv_rope: the current kv cache for rope, 32 words per token.
    topk_indices: for each query token, the indices of the top k key tokens to
      attend to.
    page_indices: flattened page indices look-up table by (seq_id, page_id).
    cu_q_lens: the cumulative sum of the effective query lengths. Similar to
      kv_lens, only the first num_seqs+1 values are valid.
    distribution: (i, j, k) represents that sequences[0:i] are decode-only,
      sequences[i:j] are chunked-prefill-only, and sequences[j:k] are mixed. The
      k is also the total number of sequences.
    sm_scale: the softmax scale which will be applied to the Q@K^T.
    vmem_limit_bytes: the vmem limit for the pallas kernel.

  Returns:
    The output of attention.
  """
  # The cache is DSV4 FP8 format.
  # nope_cache contains 448 fp8 + 7 fp8 scales,
  # rope_cache contains 64 bf16
  assert cache_kv_nope.dtype == jnp.int32
  assert cache_kv_rope.dtype == jnp.int32

  if vmem_limit_bytes is None:
    vmem_limit_bytes = DEFAULT_VMEM_LIMIT_BYTES

  _, actual_num_q_heads, actual_head_dim = q.shape

  q = prepare_q_inputs(q)  # [max_num_tokens, num_q_heads, head_dim]
  head_dim = q.shape[-1]
  attention_sinks = jnp.pad(
      attention_sinks,
      (0, q.shape[1] - actual_num_q_heads),
      constant_values=jnp.finfo(attention_sinks.dtype).min,
  )
  assert swa_accumution.dtype == q.dtype
  swa_accumution, swa_l, swa_m = prepare_swa_inputs(
      swa_accumution, swa_l, swa_m
  )

  _, page_size, _ = cache_kv_nope.shape

  _, num_q_heads, _ = q.shape
  max_num_seqs = cu_q_lens.shape[0] - 1
  num_page_indices = page_indices.shape[0]
  assert num_page_indices % max_num_seqs == 0

  def run_mla_kernel(
      q: jax.Array,  # [max_num_tokens, num_q_heads, head_dim]
      cache_kv_nope: jax.Array,  # int32[chunk_size, topk, 128]
      cache_kv_rope: jax.Array,  # int32[chunk_size, topk // 4, 128]
      kv_lens: jax.Array,  # i32[max_num_tokens]
      attention_sinks: jax.Array,  # float32[num_q_heads]
      swa_accumution: jax.Array,  # bf16[max_num_tokens, num_q_heads, head_dim]
      swa_l: jax.Array,  # float32[max_num_tokens, num_l_heads]
      swa_m: jax.Array,  # float32[max_num_tokens, num_l_heads]
      start_seq_idx: int,
      end_seq_idx: jax.Array,  # i32
      num_valid_tokens: jax.Array,  # i32
      kernel_batch_size: int,
  ):
    batch_size = kernel_batch_size
    end_seq_idx = jnp.maximum(start_seq_idx, end_seq_idx)
    grid = (cdiv(end_seq_idx - start_seq_idx, batch_size),)
    in_specs = [
        pl.BlockSpec(memory_space=pltpu.VMEM),  # attention_sinks
        pl.BlockSpec(memory_space=pltpu.HBM),  # q
        pl.BlockSpec(memory_space=pltpu.HBM),  # cache_kv_nope
        pl.BlockSpec(memory_space=pltpu.HBM),  # cache_kv_rope
        pl.BlockSpec(memory_space=pltpu.HBM),  # swa_accumution
        pl.BlockSpec(memory_space=pltpu.HBM),  # swa_l
        pl.BlockSpec(memory_space=pltpu.HBM),  # swa_m
    ]

    out_specs = pl.BlockSpec(memory_space=pltpu.HBM)  # o

    # One batch entry's worth of gathered top-k rows, per cache, in the
    # int32 / bf16 views the kernel uses.
    _, topk_rows, lanes = cache_kv_nope.shape
    bkv_nope_double_buf = pltpu.VMEM(
        (2, batch_size, topk_rows, lanes),
        jnp.int32,
    )
    _, rope_rows, lanes = cache_kv_rope.shape
    bkv_rope_double_buf = pltpu.VMEM(
        (2, batch_size, rope_rows * 2, lanes),
        jnp.bfloat16,
    )

    bq_double_bufq = pltpu.VMEM(
        (2, batch_size, num_q_heads, head_dim),
        q.dtype,
    )

    bo_double_buf = bq_double_bufq

    num_l_heads = align_to(num_q_heads, 128)
    bl_double_buf = pltpu.VMEM(
        (2, batch_size, num_l_heads),
        jnp.float32,
    )
    bm_double_buf = bl_double_buf

    swa_acc_double_buf = pltpu.VMEM(
        (2, batch_size, num_q_heads, head_dim),
        q.dtype,
    )

    scratch_shapes = [
        bkv_nope_double_buf,
        bkv_rope_double_buf,
        bq_double_bufq,
        bo_double_buf,  # Double buffering for output block.
        bl_double_buf,  # Double buffering for l output.
        bm_double_buf,  # Double buffering for m output.
        swa_acc_double_buf,  # Buffer for swa_accumution.
        # Semaphores for double buffering of
        # bkv_nope, bq, bo, swa_acc, swa_l, swa_m, bkv_rope
        pltpu.SemaphoreType.DMA((7, 2)),
    ]

    scalar_prefetches = (
        kv_lens,
        jnp.array([start_seq_idx, end_seq_idx, num_valid_tokens], jnp.int32),
        # (bi_sem_idx, bo_sem_idx)
        jnp.zeros((2,), jnp.int32),
        # seq_idx_start of the in-flight bo DMA per bo sem; -1 = none.
        jnp.full((2,), -1, jnp.int32),
    )

    gathered_topk = cache_kv_nope.shape[1]
    scope_name = f"SparseMLA-p_{gathered_topk}-bz_{batch_size}-gcz_{cache_kv_nope.shape[0]}"
    kernel = jax.named_scope(scope_name)(
        pl.pallas_call(
            functools.partial(
                _attention_kernel,
                sm_scale=sm_scale,
                batch_size=batch_size,
            ),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=len(scalar_prefetches),
                in_specs=in_specs,
                out_specs=out_specs,
                grid=grid,
                scratch_shapes=scratch_shapes,
            ),
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("arbitrary",),
                vmem_limit_bytes=vmem_limit_bytes,
                disable_bounds_checks=True,
            ),
            out_shape=jax.ShapeDtypeStruct(shape=q.shape, dtype=q.dtype),
            input_output_aliases={
                5: 0,  # Alias output activation with q
            },
            name=scope_name,
        )
    )
    return kernel(
        *scalar_prefetches,
        attention_sinks,
        q,
        cache_kv_nope,
        cache_kv_rope,
        swa_accumution,
        swa_l,
        swa_m,
    )

  tokens_per_seq = cu_q_lens[1:] - cu_q_lens[:-1]
  seq_ids_segment = jnp.repeat(
      jnp.arange(max_num_seqs), tokens_per_seq, total_repeat_length=q.shape[0]
  )
  assert topk_indices is not None
  kv_lens = jnp.sum(topk_indices != -1, axis=-1)

  seq_page_ids = topk_indices // page_size
  token_offset = topk_indices % page_size
  topk = topk_indices.shape[-1]
  page_ids = gather_page_ids(
      page_indices, seq_page_ids, seq_ids_segment, max_num_seqs
  )

  # For the "-1" padding elements in topk_indices, we scatter the corresponding
  # page_ids and token_offset to avoid gather memory access hotspotting.
  is_padding = topk_indices == -1
  total_num_pages = cache_kv_nope.shape[0]
  flat_element_index = jnp.arange(q.shape[0] * topk, dtype=jnp.int32).reshape(
      q.shape[0], topk
  )
  # 104729 and 15485863 are randomly chosen large prime numbers.
  scattered_page_ids = (flat_element_index * 104729) % total_num_pages
  scattered_token_offset = (flat_element_index * 15485863) % page_size
  page_ids = jnp.where(is_padding, scattered_page_ids, page_ids)
  token_offset = jnp.where(
      is_padding,
      scattered_token_offset,
      token_offset,
  )

  assert page_ids.shape == (q.shape[0], topk)
  gather_indices = (page_ids * page_size + token_offset).reshape(-1)
  num_chunks = cdiv(q.shape[0], gather_and_attention_chunk_size)

  for i in range(num_chunks):
    start_pos = i * gather_and_attention_chunk_size
    end_pos = min(start_pos + gather_and_attention_chunk_size, q.shape[0])
    chunk_size = end_pos - start_pos
    indices = gather_indices[start_pos * topk : end_pos * topk]

    # Batching
    kernel_batch_size = _largest_divisor(
        chunk_size, attention_kernel_batch_size
    )
    assert chunk_size % kernel_batch_size == 0
    # The kernel grid walks [start_pos, batch_end) in `kernel_batch_size`
    # steps, so `batch_end - start_pos` MUST be a multiple of
    # `kernel_batch_size`.
    batch_end = start_pos + (
        cdiv(
            jnp.maximum(
                0,
                jnp.minimum(
                    cu_q_lens[distribution[2]],
                    end_pos,
                )
                - start_pos,
            ),
            kernel_batch_size,
        )
        * kernel_batch_size
    )
    num_valid_indices = jnp.maximum(0, batch_end - start_pos) * topk

    # For prefilling of short sequences (or early in the sequence), there are
    # very few KVs in the sequence, so different qs' selected topk have large
    # overlap. This causes gather read hotspotting (30%+ degradation compared
    # to the no-duplicate-indices case). Sorting sequences by length and using
    # dense attention below a threshold could avoid this.
    gathered_nope_buffer, gathered_rope_buffer = _sc_csa_gather(
        cache_kv_nope,
        cache_kv_rope,
        indices,
        num_valid_indices=num_valid_indices,
        top_k=topk,
    )
    gathered_nope_buffer = gathered_nope_buffer.reshape(chunk_size, topk, -1)
    gathered_rope_buffer = gathered_rope_buffer.reshape(
        chunk_size, topk // 4, -1
    )

    q = run_mla_kernel(
        q,
        gathered_nope_buffer,
        gathered_rope_buffer,
        kv_lens,
        attention_sinks,
        swa_accumution,
        swa_l,
        swa_m,
        start_seq_idx=start_pos,
        end_seq_idx=batch_end,
        num_valid_tokens=cu_q_lens[distribution[2]],
        kernel_batch_size=kernel_batch_size,
    )
  return prepare_outputs(
      q, actual_num_q_heads, actual_head_dim
  )  # [max_num_tokens, actual_num_q_heads, actual_head_dim]

def _dequantize_xla(cache_kv_nope, cache_kv_rope):
  num_pages, page_size, _ = cache_kv_nope.shape
  words = lax.bitcast_convert_type(cache_kv_nope, jnp.uint32)
  slabs = jnp.stack([
      ((words >> (8 * b)) & 0xFF).astype(jnp.uint8) for b in range(4)
  ], axis=-2).reshape(num_pages, page_size, 512)
  quant = lax.bitcast_convert_type(
      slabs[..., :NOPE_DIM], jnp.float8_e4m3fn).reshape(
          num_pages, page_size, NOPE_DIM // NOPE_SCALE_PERIOD,
          NOPE_SCALE_PERIOD)
  scales = lax.bitcast_convert_type(
      slabs[..., NOPE_DIM:], jnp.float8_e8m0fnu)
  nope = (quant.astype(jnp.bfloat16)
          * scales[..., None, :].astype(jnp.bfloat16)).reshape(
              num_pages, page_size, NOPE_DIM)
  rope_words = lax.bitcast_convert_type(
      cache_kv_rope.reshape(num_pages, page_size, 32), jnp.uint32)
  rope_bits = jnp.concatenate(
      [rope_words & 0xFFFF, rope_words >> 16], axis=-1).astype(jnp.uint16)
  rope = lax.bitcast_convert_type(rope_bits, jnp.bfloat16)
  return jnp.concatenate([nope, rope], axis=-1)


def _run_xla(q, cache_kv_nope, cache_kv_rope, topk_indices, page_indices,
             cu_q_lens, distribution, attention_sinks, swa_accumulation,
             swa_l, swa_m):
  kv = _dequantize_xla(cache_kv_nope, cache_kv_rope)
  max_num_tokens = q.shape[0]
  _, page_size, _ = cache_kv_nope.shape
  max_num_seqs = cu_q_lens.shape[0] - 1
  pages_per_seq = page_indices.shape[0] // max_num_seqs
  page_table = page_indices.reshape(max_num_seqs, pages_per_seq)
  valid_seq = jnp.arange(max_num_seqs, dtype=jnp.int32) < distribution[2]
  tokens_per_seq = jnp.where(valid_seq, cu_q_lens[1:] - cu_q_lens[:-1], 0)
  seq_ids = jnp.repeat(jnp.arange(max_num_seqs, dtype=jnp.int32),
                       tokens_per_seq, total_repeat_length=max_num_tokens)
  valid = topk_indices != -1
  safe = jnp.where(valid, topk_indices, 0)
  physical_pages = jnp.take_along_axis(
      page_table[seq_ids],
      jnp.clip(safe // page_size, 0, pages_per_seq - 1), axis=-1)
  gathered = kv[physical_pages, safe % page_size]
  gathered = jnp.where(valid[..., None], gathered, 0)
  logits = jnp.einsum("lhd,lkd->lhk", q, gathered,
                      preferred_element_type=jnp.float32)
  logits = jnp.where(valid[:, None, :], logits, jnp.finfo(jnp.float32).min)
  m = jnp.maximum(swa_m, logits.max(axis=-1))
  previous_scale = jnp.exp(swa_m - m)
  probabilities = jnp.exp(logits - m[..., None])
  denominator = (swa_l * previous_scale + probabilities.sum(axis=-1)
                 + jnp.exp(attention_sinks[None, :] - m))
  numerator = (
      swa_accumulation.astype(jnp.float32) * previous_scale[..., None]
      + jnp.einsum("lhk,lkd->lhd", probabilities, gathered,
                   preferred_element_type=jnp.float32))
  return (numerator / denominator[..., None]).astype(q.dtype)


def run(q, cache_kv_nope, cache_kv_rope, topk_indices, page_indices,
        cu_q_lens, distribution, attention_sinks, swa_accumulation, swa_l,
        swa_m):
  if jax.default_backend() != "tpu":
    return _run_xla(
        q, cache_kv_nope, cache_kv_rope, topk_indices, page_indices,
        cu_q_lens, distribution, attention_sinks, swa_accumulation, swa_l,
        swa_m)
  total_seq_tokens = page_indices.shape[0] * cache_kv_nope.shape[1]
  has_kv_reuse = q.shape[0] * topk_indices.shape[1] >= 2 * total_seq_tokens
  use_tc = has_kv_reuse and topk_indices.shape[1] >= 512
  if not use_tc:
    return _sc_sparse_mla(
        q, cache_kv_nope, cache_kv_rope, topk_indices, page_indices,
        cu_q_lens, distribution, attention_sinks, swa_accumulation, swa_l,
        swa_m, sm_scale=1.0, gather_and_attention_chunk_size=128,
        attention_kernel_batch_size=16, vmem_limit_bytes=64 * 1024 * 1024)
  return _sparse_mla(
      q, cache_kv_nope, cache_kv_rope, topk_indices, page_indices,
      cu_q_lens, distribution, attention_sinks, swa_accumulation, swa_l,
      swa_m, sm_scale=1.0, gather_and_attention_chunk_size=128,
      attention_kernel_batch_size=16, vmem_limit_bytes=None)

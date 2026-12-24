"""SparseMLA forward for TPU v7x: SparseCore row gather + TensorCore attention.

Same pipeline as the upstream Tokamax kernel (page-id gather, SparseCore
`pl.Indirect` gather of the packed rows, batched TensorCore attention with
manual double buffering), with the per-token work trimmed:
  * P@V runs as a bf16 x bf16 MXU matmul (upstream promotes to f32 x f32),
  * no KV row masking (masked scores give p == 0 exactly),
  * no output/q aliasing (no defensive copy of q), static grid bookkeeping.
"""

import functools

import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc
import jax.numpy as jnp

NOPE_DIM = 448
NOPE_SCALE_PERIOD = 64
ROW_WORDS = 128
ROPE_WORDS = 32
VMEM_LIMIT_BYTES = 100 * 1024 * 1024
MAX_BATCH = 16
PAGE_CHUNK = 128
NUM_STREAMS = 4


def _on_tpu():
  return jax.default_backend() == "tpu"


def _interp():
  return {} if _on_tpu() else {"interpret": pltpu.InterpretParams()}


def _cdiv(a, b):
  return (a + b - 1) // b


def _largest_divisor(x, cap):
  for candidate in range(min(x, cap), 0, -1):
    if x % candidate == 0:
      return candidate
  return 1


# ----------------------------------------------------------------------------
# Logical page -> physical page lookup (TensorCore, lane gather).
# ----------------------------------------------------------------------------
def _page_ids_kernel(windows_ref, logical_ref, out_ref, *, num_chunks):
  logical = logical_ref[...]
  out = jnp.zeros_like(logical)
  for c in range(num_chunks):
    window_chunk = windows_ref[:, c * PAGE_CHUNK:(c + 1) * PAGE_CHUNK]
    local = logical - c * PAGE_CHUNK
    gathered = jnp.take_along_axis(
        window_chunk, jnp.clip(local, 0, PAGE_CHUNK - 1), axis=1
    )
    out = jnp.where((local >= 0) & (local < PAGE_CHUNK), gathered, out)
  out_ref[...] = out


def _gather_page_ids(page_indices, seq_page_ids, seq_ids, max_num_seqs,
                     block_tokens=8):
  num_tokens, topk = seq_page_ids.shape
  pages_per_seq = page_indices.shape[0] // max_num_seqs
  num_chunks = _cdiv(pages_per_seq, PAGE_CHUNK)
  padded_pps = num_chunks * PAGE_CHUNK

  page_table = page_indices.reshape(max_num_seqs, pages_per_seq)
  if padded_pps != pages_per_seq:
    page_table = jnp.pad(page_table, ((0, 0), (0, padded_pps - pages_per_seq)))
  windows = page_table[seq_ids]
  logical = jnp.clip(seq_page_ids, 0, pages_per_seq - 1)

  padded_tokens = _cdiv(num_tokens, block_tokens) * block_tokens
  if padded_tokens != num_tokens:
    pad = padded_tokens - num_tokens
    windows = jnp.pad(windows, ((0, pad), (0, 0)))
    logical = jnp.pad(logical, ((0, pad), (0, 0)))

  out = pl.pallas_call(
      functools.partial(_page_ids_kernel, num_chunks=num_chunks),
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=0,
          in_specs=[
              pl.BlockSpec((block_tokens, padded_pps), lambda t: (t, 0)),
              pl.BlockSpec((block_tokens, topk), lambda t: (t, 0)),
          ],
          out_specs=pl.BlockSpec((block_tokens, topk), lambda t: (t, 0)),
          grid=(padded_tokens // block_tokens,),
      ),
      out_shape=jax.ShapeDtypeStruct((padded_tokens, topk), jnp.int32),
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=("arbitrary",),
          disable_bounds_checks=True,
      ),
      name="gather_page_ids",
      **_interp(),
  )(windows, logical)
  return out[:num_tokens]


# ----------------------------------------------------------------------------
# SparseCore gather of the packed nope / rope rows.
# ----------------------------------------------------------------------------
def _sc_gather_kernel(nope_in_hbm_ref, rope_in_hbm_ref, indices_hbm_ref,
                      valid_indices_ref, nope_out_hbm_ref, rope_out_hbm_ref,
                      nope_sem, *, core_axis_name, subcore_axis_name,
                      num_row_subchunks, num_streams, top_k, num_simd_lanes):
  num_cores = lax.axis_size((core_axis_name, subcore_axis_name))
  row_subchunk_size = num_simd_lanes
  row_chunk_size = row_subchunk_size * num_row_subchunks
  block_size = row_chunk_size * num_cores
  num_blocks = pl.cdiv(indices_hbm_ref.shape[0], block_size)

  core_index = lax.axis_index((core_axis_name, subcore_axis_name))

  nope_in_cols = nope_in_hbm_ref.shape[1]
  rope_in_cols = rope_in_hbm_ref.shape[1]
  rope_out_cols = rope_out_hbm_ref.shape[1] // 2

  def process_rope(gather_ref, out_ref, out_row_base=0):
    for t in range(num_simd_lanes // 2):
      even = gather_ref[pl.ds(2 * t, 1), :]
      odd = gather_ref[pl.ds(2 * t + 1, 1), :]
      row = pl.ds(out_row_base + t, 1)
      out_ref[row, pl.ds(0, rope_in_cols)] = jnp.bitwise_or(
          jnp.bitwise_and(even, 0xFFFF), jnp.left_shift(odd, 16)
      )
      out_ref[row, pl.ds(rope_in_cols, rope_in_cols)] = jnp.bitwise_or(
          lax.shift_right_logical(even, 16),
          jnp.bitwise_and(odd, jnp.int32(-65536)),
      )

  def outer_pipeline(outer_step, idx_ref, valid_ref):
    valid_indices = valid_ref[pl.ds(0, row_subchunk_size)][0]
    b = outer_step.index[0]
    out_row_base = (b * num_cores + core_index) * num_row_subchunks

    def subchunk(r, s):
      return r * num_streams + s

    def idx_window(r, s):
      return idx_ref[
          pl.ds(subchunk(r, s) * row_subchunk_size, row_subchunk_size)
      ]

    rope_rows_per_stream = row_subchunk_size // 2

    def _body(inner_step, *refs):
      r = inner_step.index[0]
      nope_g = refs[0 * num_streams:1 * num_streams]
      rope_g = refs[1 * num_streams:2 * num_streams]
      rope_o = refs[2 * num_streams]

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

      for copy in nope_copies:
        copy.wait()

    nope_in_specs = tuple(
        pl.BlockSpec(
            (pl.Indirect(row_subchunk_size), nope_in_cols),
            lambda r, s=s: (idx_window(r, s), 0),
        )
        for s in range(num_streams)
    )
    rope_in_specs = tuple(
        pl.BlockSpec(
            (pl.Indirect(row_subchunk_size), rope_in_cols),
            lambda r, s=s: (idx_window(r, s), 0),
        )
        for s in range(num_streams)
    )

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


def _sc_gather(nope_cache, rope_cache, indices, top_k):
  """nope_out[i] = packed nope row of entry i; rope_out pairs entry i of a
  top_k period with entry i + top_k // 2 (bf16 [N // 2, 128] once bitcast)."""
  nope_cache = nope_cache.reshape(-1, ROW_WORDS)
  rope_cache = rope_cache.reshape(-1, ROPE_WORDS)
  sc_info = pltpu.get_tpu_info().sparse_core
  out_size = indices.shape[0]
  num_simd_lanes = sc_info.num_lanes
  num_cores = sc_info.num_cores * sc_info.num_subcores
  row_subchunk_size = num_simd_lanes
  num_streams = NUM_STREAMS
  while (top_k // 2) % (num_streams * row_subchunk_size):
    num_streams //= 2
  valid_indices = jnp.full((row_subchunk_size,), out_size, dtype=jnp.int32)

  num_row_subchunks = top_k // row_subchunk_size
  row_chunk_size = row_subchunk_size * num_row_subchunks
  block_size = row_chunk_size * num_cores
  out_pad_size = _cdiv(out_size, block_size) * block_size - out_size
  if out_pad_size:
    num_rows = nope_cache.shape[0]
    pad = (jnp.arange(out_pad_size, dtype=indices.dtype) * 104729) % num_rows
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
          num_simd_lanes=num_simd_lanes,
      ),
      out_type=(
          jax.ShapeDtypeStruct((out_size + out_pad_size, ROW_WORDS),
                               jnp.int32),
          jax.ShapeDtypeStruct(((out_size + out_pad_size) // 4, ROW_WORDS),
                               jnp.int32),
      ),
      scratch_types=(pltpu.SemaphoreType.DMA((num_streams,)),),
      compiler_params=pltpu.CompilerParams(
          use_tc_tiling_on_sc=False,
          needs_layout_passes=True,
          disable_bounds_checks=True,
      ),
      mesh=vector_mesh,
      name="sc_csa_gather",
  )(nope_cache, rope_cache, indices, valid_indices)
  return nope_out[:out_size], rope_out[:out_size // 4]


def _emulated_gather(nope_cache, rope_cache, indices, top_k):
  """Plain-XLA stand-in for `_sc_gather` (same output layout); CPU checks only."""
  n = indices.shape[0]
  nope_out = nope_cache.reshape(-1, ROW_WORDS)[indices]
  words = lax.bitcast_convert_type(
      rope_cache.reshape(-1, ROPE_WORDS)[indices], jnp.uint32
  )
  vals = jnp.concatenate([words & 0xFFFF, words >> 16], axis=-1)  # [n, 64]
  vals = vals.reshape(n // top_k, 2, top_k // 2, 64)
  rows = jnp.concatenate([vals[:, 0], vals[:, 1]], axis=-1)  # [P, top_k/2, 128]
  # Interpret mode has no HBM `ref.bitcast`, so hand the kernel the bf16 view
  # itself: bf16 rows 2r / 2r + 1 are the low / high halves of int32 row r.
  rope_out = lax.bitcast_convert_type(
      rows.reshape(n // 2, ROW_WORDS).astype(jnp.uint16), jnp.bfloat16)
  return nope_out, rope_out


# ----------------------------------------------------------------------------
# TensorCore attention over the gathered rows.
# ----------------------------------------------------------------------------
def _dequant_nope(words):
  planes = [
      lax.shift_right_logical(words, 8 * b).astype(jnp.uint8) for b in range(4)
  ]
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


def _attention_kernel(
    kv_lens_ref,  # [num_tokens] number of valid top-k entries per token
    sinks_ref,  # f32[num_heads]
    q_hbm_ref,  # bf16[T, H, D]
    nope_hbm_ref,  # i32[T, topk, 128]
    rope_hbm_ref,  # i32[T, topk // 4, 128]
    acc_hbm_ref,  # bf16[T, H, D]
    l_hbm_ref,  # f32[T, HL]
    m_hbm_ref,  # f32[T, HL]
    topk_hbm_ref,  # i32[T, topk]
    o_hbm_ref,  # bf16[T, H, D]
    bnope_ref,  # i32[2, B, topk, 128]
    brope_ref,  # bf16[2, B, topk // 2, 128]
    bq_ref,  # bf16[2, B, H, D]
    bo_ref,  # bf16[2, B, H, D]
    bl_ref,  # f32[2, B, HL]
    bm_ref,  # f32[2, B, HL]
    bacc_ref,  # bf16[2, B, H, D]
    btopk_ref,  # i32[2, B, topk]
    sems,  # [8, 2]
    *,
    batch_size,
    num_steps,
):
  _, num_heads, _ = q_hbm_ref.shape
  if rope_hbm_ref.dtype != jnp.bfloat16:
    rope_hbm_ref = rope_hbm_ref.bitcast(jnp.bfloat16)
  bkv_sz = rope_hbm_ref.shape[1] * 2
  q_dtype = q_hbm_ref.dtype

  pid = pl.program_id(0)
  cur = lax.rem(pid, 2)
  nxt = 1 - cur
  tok0 = pid * batch_size

  def in_copies(start, slot):
    rows = pl.ds(start, batch_size)
    return (
        pltpu.make_async_copy(
            q_hbm_ref.at[rows], bq_ref.at[slot], sems.at[1, slot]),
        pltpu.make_async_copy(
            acc_hbm_ref.at[rows], bacc_ref.at[slot], sems.at[3, slot]),
        pltpu.make_async_copy(
            l_hbm_ref.at[rows], bl_ref.at[slot], sems.at[4, slot]),
        pltpu.make_async_copy(
            m_hbm_ref.at[rows], bm_ref.at[slot], sems.at[5, slot]),
        pltpu.make_async_copy(
            topk_hbm_ref.at[rows], btopk_ref.at[slot], sems.at[7, slot]),
        pltpu.make_async_copy(
            nope_hbm_ref.at[rows], bnope_ref.at[slot], sems.at[0, slot]),
        pltpu.make_async_copy(
            rope_hbm_ref.at[rows], brope_ref.at[slot], sems.at[6, slot]),
    )

  def out_copy(start, slot):
    return pltpu.make_async_copy(
        bo_ref.at[slot], o_hbm_ref.at[pl.ds(start, batch_size)],
        sems.at[2, slot])

  def load_bkv(b):
    nope = _dequant_nope(bnope_ref.at[cur, b][...])
    rope = brope_ref.at[cur, b][...]
    rope = rope.reshape(bkv_sz // 2, -1)
    rope_dim = rope.shape[-1] // 2
    rope = jnp.concatenate([rope[:, :rope_dim], rope[:, rope_dim:]], axis=0)
    return jnp.concatenate([nope, rope], axis=-1)

  def qk_softmax(q, kv, swa_m, swa_l, sinks, b, masked):
    s = jnp.einsum("nd,md->nm", q, kv, preferred_element_type=jnp.float32)
    if masked:
      tk = btopk_ref.at[cur][pl.ds(b, 1), :]  # i32[1, topk]
      valid = jnp.broadcast_to(tk, s.shape) >= 0
      s = jnp.where(valid, s, jnp.finfo(s.dtype).min)
    s_rowmax = jnp.max(s, axis=1, keepdims=True)
    m_curr = jnp.maximum(swa_m, s_rowmax)
    p = jnp.exp(s - m_curr)
    exp_m_diff = jnp.exp(swa_m - m_curr)
    p_rowsum = jnp.sum(p, axis=1, keepdims=True)
    l_total = exp_m_diff * swa_l + p_rowsum + jnp.exp(sinks - m_curr)
    # bf16 probabilities: the P@V matmul then runs bf16 x bf16 on the MXU
    # (relative rounding error <= 2^-9, far inside the 1e-2 rtol).
    return p.astype(jnp.bfloat16), exp_m_diff, l_total

  def pv_out(p, kv, exp_m_diff, swa_acc, l_total):
    pv = jnp.einsum("nm,md->nd", p, kv, preferred_element_type=jnp.float32)
    acc = exp_m_diff * swa_acc + pv
    return (acc * pltpu.reciprocal(l_total, approx=True)).astype(q_dtype)

  def process(masked):
    sinks = sinks_ref[...][..., None]
    prev = None
    prev_out = None
    for b in range(batch_size):
      bkv = load_bkv(b)
      bq = bq_ref.at[cur, b][...]
      if prev_out is not None:
        # Same artificial dependency as upstream: limits QK run-ahead so the
        # MXU and VPU work interleave.
        bq = jnp.where(prev_out == jnp.inf, prev_out, bq)
      swa_acc = bacc_ref[cur, b, ...]
      swa_l = bl_ref[cur, b, :num_heads][..., None]
      swa_m = bm_ref[cur, b, :num_heads][..., None]
      p, exp_m_diff, l_total = qk_softmax(
          bq, bkv, swa_m, swa_l, sinks, b, masked)
      if prev is not None:
        out = pv_out(*prev)
        bo_ref.at[cur, b - 1][...] = out
        prev_out = out
      prev = (p, bkv, exp_m_diff, swa_acc, l_total)
    bo_ref.at[cur, batch_size - 1][...] = pv_out(*prev)

  @pl.when(pid == 0)
  def _prologue():
    for cp in in_copies(0, 0):
      cp.start()

  if num_steps > 1:
    @pl.when(pid + 1 < num_steps)
    def _prefetch_next():
      for cp in in_copies(tok0 + batch_size, nxt):
        cp.start()

  for cp in in_copies(tok0, cur):
    cp.wait()

  if num_steps > 2:
    @pl.when(pid >= 2)
    def _wait_prev_out():
      out_copy(tok0 - 2 * batch_size, cur).wait()

  all_full = kv_lens_ref[tok0] >= bkv_sz
  for b in range(1, batch_size):
    all_full = jnp.logical_and(all_full, kv_lens_ref[tok0 + b] >= bkv_sz)

  @pl.when(all_full)
  def _process_full():
    process(masked=False)

  @pl.when(jnp.logical_not(all_full))
  def _process_masked():
    process(masked=True)

  out_copy(tok0, cur).start()

  @pl.when(pid == num_steps - 1)
  def _epilogue():
    out_copy(tok0, cur).wait()
    if num_steps > 1:
      out_copy(tok0 - batch_size, nxt).wait()


def _attention(q, nope, rope, kv_lens, sinks, swa_acc, swa_l, swa_m,
               topk_indices):
  num_tokens, num_heads, head_dim = q.shape
  topk = topk_indices.shape[1]
  batch_size = _largest_divisor(num_tokens, MAX_BATCH)
  num_steps = num_tokens // batch_size
  num_l_heads = swa_l.shape[1]

  hbm = pl.BlockSpec(memory_space=pltpu.HBM)
  in_specs = [pl.BlockSpec(memory_space=pltpu.VMEM)] + [hbm] * 7
  wide = pltpu.VMEM((2, batch_size, num_heads, head_dim), q.dtype)
  narrow = pltpu.VMEM((2, batch_size, num_l_heads), jnp.float32)
  scratch_shapes = [
      pltpu.VMEM((2, batch_size, topk, ROW_WORDS), jnp.int32),
      pltpu.VMEM((2, batch_size, topk // 2, ROW_WORDS), jnp.bfloat16),
      wide,  # q
      wide,  # out
      narrow,  # l
      narrow,  # m
      wide,  # swa accumulation
      pltpu.VMEM((2, batch_size, topk), jnp.int32),
      pltpu.SemaphoreType.DMA((8, 2)),
  ]
  return pl.pallas_call(
      functools.partial(
          _attention_kernel, batch_size=batch_size, num_steps=num_steps),
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=1,
          in_specs=in_specs,
          out_specs=hbm,
          grid=(num_steps,),
          scratch_shapes=scratch_shapes,
      ),
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=("arbitrary",),
          vmem_limit_bytes=VMEM_LIMIT_BYTES,
          disable_bounds_checks=True,
      ),
      out_shape=jax.ShapeDtypeStruct(q.shape, q.dtype),
      name="sparse_mla_attention",
      **_interp(),
  )(kv_lens, sinks, q, nope, rope, swa_acc, swa_l, swa_m, topk_indices)


def run(q, cache_kv_nope, cache_kv_rope, topk_indices, page_indices,
        cu_q_lens, distribution, attention_sinks, swa_accumulation, swa_l,
        swa_m):
  del distribution  # every token row belongs to a live sequence
  num_tokens, num_heads, _ = q.shape
  total_num_pages, page_size, _ = cache_kv_nope.shape
  max_num_seqs = cu_q_lens.shape[0] - 1
  topk = topk_indices.shape[1]

  num_l_heads = _cdiv(num_heads, 128) * 128
  if num_l_heads != num_heads:
    lpad = ((0, 0), (0, num_l_heads - num_heads))
    swa_l = jnp.pad(swa_l, lpad)
    swa_m = jnp.pad(swa_m, lpad)

  tokens_per_seq = cu_q_lens[1:] - cu_q_lens[:-1]
  seq_ids = jnp.repeat(
      jnp.arange(max_num_seqs), tokens_per_seq, total_repeat_length=num_tokens
  )
  is_padding = topk_indices < 0
  kv_lens = jnp.sum(jnp.logical_not(is_padding), axis=-1).astype(jnp.int32)

  seq_page_ids = topk_indices // page_size
  token_offset = topk_indices % page_size
  page_ids = _gather_page_ids(page_indices, seq_page_ids, seq_ids,
                              max_num_seqs)

  # Padding entries read spread-out rows (no gather hot spot); their scores
  # are masked, so what they read never reaches the output.
  flat = jnp.arange(num_tokens * topk, dtype=jnp.int32).reshape(
      num_tokens, topk)
  page_ids = jnp.where(is_padding, (flat * 104729) % total_num_pages, page_ids)
  token_offset = jnp.where(
      is_padding, (flat * 15485863) % page_size, token_offset)
  gather_indices = (page_ids * page_size + token_offset).reshape(-1)

  gather = _sc_gather if _on_tpu() else _emulated_gather
  nope, rope = gather(cache_kv_nope, cache_kv_rope, gather_indices, topk)
  nope = nope.reshape(num_tokens, topk, ROW_WORDS)
  rope = rope.reshape(num_tokens, -1, ROW_WORDS)  # i32 [T, topk // 4, 128]

  return _attention(q, nope, rope, kv_lens, attention_sinks, swa_accumulation,
                    swa_l, swa_m, topk_indices)

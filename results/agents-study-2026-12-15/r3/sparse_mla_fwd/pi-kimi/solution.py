"""Shape-specialized SparseMLA forward for TPU v7x."""

import functools
from typing import Any

import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc
import jax.numpy as jnp


# Upper bound on `num_streams`. Larger values hang the kernel on TPU7x.
MAX_NUM_STREAMS = 4


def main_kernel(
    nope_in_hbm_ref: Any,
    rope_in_hbm_ref: Any,
    indices_hbm_ref: Any,
    valid_indices_ref: Any,
    nope_out_hbm_ref: Any,
    rope_out_hbm_ref: Any,
    nope_sem: Any,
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
def csa_gather(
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
          main_kernel,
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


DEFAULT_VMEM_LIMIT_BYTES = 100 * 1024 * 1024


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


def get_kv_cache_shape(
    total_num_pages,
    page_size,
    kv_dim,
    kv_dtype,
):
  kv_packing = get_dtype_packing(kv_dtype)
  return (
      total_num_pages,
      align_to(page_size, kv_packing) // kv_packing,
      kv_packing,
      align_to(kv_dim, 128),
  )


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
    block_tokens: int = 16,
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


# Main Attention kernel for DeepSeek V4 CSA (gather and attention)
# Note that the compressed kv tokens of current batch (current forward pass)
# have been written to the `cache_kv` by the compressor module before calling
# this function, `kv_lens` reflects the length after compressed kv cache write.
@functools.partial(
    jax.jit,
    static_argnames=(
        "sm_scale",
        "attention_kernel_batch_size",
        "gather_and_attention_chunk_size",
        "vmem_limit_bytes",
    ),
)
def sparse_ragged_paged_attention(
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
    gathered_nope_buffer, gathered_rope_buffer = csa_gather(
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
    scales = lax.bitcast_convert_type(
        slabs[..., NOPE_DIM:], jnp.float8_e8m0fnu
    )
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


def _xla_run(q, cache_kv_nope, cache_kv_rope, topk_indices, page_indices,
        cu_q_lens, distribution, attention_sinks, swa_accumulation, swa_l,
        swa_m):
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
    logits = jnp.where(
        valid[:, None, :], logits, jnp.finfo(jnp.float32).min
    )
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
  if jax.default_backend() != "tpu":
    return _xla_run(q, cache_kv_nope, cache_kv_rope, topk_indices,
                    page_indices, cu_q_lens, distribution, attention_sinks,
                    swa_accumulation, swa_l, swa_m)
  return sparse_ragged_paged_attention(
      q, cache_kv_nope, cache_kv_rope, topk_indices, page_indices,
      cu_q_lens, distribution, attention_sinks, swa_accumulation, swa_l,
      swa_m, sm_scale=1.0, gather_and_attention_chunk_size=128,
      attention_kernel_batch_size=30, vmem_limit_bytes=64 * 1024 * 1024)

"""Ragged gather-reduce (MoE combine) on the TPU v7x SparseCore.

The SparseCore kernel keeps the destination-major structure of the shipped
Tokamax kernel (64-token blocks, float32 VMEM accumulator, indirect row-pair
gather); the gains are in the XLA pre-pass that builds the per-block route
metadata:

* two routes per token: no compaction at all. Routes stay in place, masked
  routes get weight zero, and every block takes the adjacent-pair fast path.
* otherwise: one two-operand key/payload sort (validity, destination, route
  and source row packed into one int32 key; the weight rides along) replaces
  the stable argsort plus four take_along_axis gathers.
"""

import dataclasses
import functools

import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc
import jax.numpy as jnp
import numpy as np

# Destination tokens per vector op; equals the SparseCore lane count.
TOKEN_SUBCHUNK = 16
NUM_TOKEN_SUBCHUNKS = 4
TOKEN_BLOCK = TOKEN_SUBCHUNK * NUM_TOKEN_SUBCHUNKS
TOKEN_BITS = 6  # log2(TOKEN_BLOCK)
# Route metadata word: source row in the low bits, destination token above.
ROUTE_INDEX_BITS = 20
ROUTE_INDEX_MASK = (1 << ROUTE_INDEX_BITS) - 1
MAX_SOURCE_ROWS = 1 << ROUTE_INDEX_BITS


@dataclasses.dataclass(frozen=True)
class _Hw:
  """The TPU v7x numbers the kernel layout depends on."""

  num_lanes: int = 128
  num_sublanes: int = 8
  sc_cores: int = 2
  sc_subcores: int = 16
  sc_lanes: int = 16
  sc_vmem_bytes: int = 524288


def _on_tpu():
  return jax.default_backend() == "tpu"


def _hardware():
  if _on_tpu():
    info = pltpu.get_tpu_info()
    sc = info.sparse_core
    if sc is not None:
      return _Hw(
          num_lanes=info.num_lanes,
          num_sublanes=info.num_sublanes,
          sc_cores=sc.num_cores,
          sc_subcores=sc.num_subcores,
          sc_lanes=sc.num_lanes,
          sc_vmem_bytes=sc.vmem_capacity_bytes,
      )
  return _Hw()


def _num_column_partitions(hidden_size, num_cores, num_lanes):
  preferred_num_stages = 4
  ncp = 1
  while (
      num_cores % (ncp * 2) == 0
      and hidden_size % (num_lanes * ncp * 2) == 0
      and hidden_size // (ncp * 2 * num_lanes) >= preferred_num_stages
  ):
    ncp *= 2
  if ncp >= 2 and hidden_size <= 1024 * (ncp // 2):
    ncp //= 2
  return ncp


def _subcore_vmem_bytes(col_chunk_size, routes_per_token, hw):
  tile_words = hw.num_sublanes * hw.num_lanes
  round_up = lambda words: pl.cdiv(words, tile_words) * tile_words
  words = (
      TOKEN_BLOCK * col_chunk_size
      + 2 * (TOKEN_SUBCHUNK // 2) * col_chunk_size
      + 2 * TOKEN_SUBCHUNK * col_chunk_size
      + 2
      * (
          2 * round_up(TOKEN_BLOCK * routes_per_token)
          + round_up(TOKEN_SUBCHUNK)
      )
  )
  return 4 * words


def _col_chunk_size(col_size, routes_per_token, hw):
  for num_col_chunks in range(1, col_size // hw.num_lanes + 1):
    chunk_size, remainder = divmod(col_size, num_col_chunks)
    if (
        not remainder
        and chunk_size % hw.num_lanes == 0
        and _subcore_vmem_bytes(chunk_size, routes_per_token, hw)
        <= hw.sc_vmem_bytes
    ):
      return chunk_size
  return None


def _supported(x, routes_per_token, hw):
  num_rows, hidden_size = x.shape
  return (
      hw.sc_lanes == TOKEN_SUBCHUNK
      and x.dtype == jnp.bfloat16
      and hidden_size % hw.num_lanes == 0
      and num_rows + num_rows % 2 <= MAX_SOURCE_ROWS
      and _col_chunk_size(hw.num_lanes, routes_per_token, hw) is not None
  )


def _main_kernel(
    x_hbm_ref,
    route_metadata_hbm_ref,
    route_weights_hbm_ref,
    route_counts_hbm_ref,
    out_hbm_ref,
    accum_vmem_ref,
    out_tile_vmem_ref,
    sem_ref,
    *,
    core_axis_name,
    subcore_axis_name,
    num_column_partitions,
    num_col_chunks,
    blocks_per_row_partition,
    routes_per_token,
):
  """Reduces `blocks_per_row_partition` destination blocks on one subcore."""
  core_id = lax.axis_index((core_axis_name, subcore_axis_name))
  row_partition_id = core_id // num_column_partitions
  col_partition_id = core_id % num_column_partitions
  col_chunk_size = accum_vmem_ref.shape[-1]
  col_start = col_partition_id * num_col_chunks * col_chunk_size
  metadata_block_size = routes_per_token * TOKEN_BLOCK
  # bf16 rows 2r and 2r + 1 are the low and high halves of int32 row r.
  x_32b_hbm_ref = x_hbm_ref.bitcast(jnp.int32)
  out_32b_hbm_ref = out_hbm_ref.bitcast(jnp.uint32)

  def metadata_block_index(block_id):
    return (row_partition_id * blocks_per_row_partition + block_id,)

  @functools.partial(
      pltpu.emit_pipeline,
      grid=(blocks_per_row_partition,),
      in_specs=(
          pl.BlockSpec((metadata_block_size,), metadata_block_index),
          pl.BlockSpec((metadata_block_size,), metadata_block_index),
          pl.BlockSpec((TOKEN_SUBCHUNK,), metadata_block_index),
      ),
      out_specs=(),
      _explicit_indices=True,
  )
  def token_block_pipeline(
      outer_step,
      route_metadata_ref,
      route_weights_ref,
      route_counts_ref,
      output_sem_ref,
  ):
    block_id = outer_step.index[0]
    global_block_id = row_partition_id * blocks_per_row_partition + block_id
    valid_route_count = route_counts_ref[...][0]
    # Count 128 means: exactly two adjacent routes per token.
    fixed_two_routes = valid_route_count == 2 * TOKEN_BLOCK
    num_route_chunks = pl.cdiv(valid_route_count, TOKEN_SUBCHUNK)

    def reduce_col_chunk(col_chunk_id):
      chunk_start = col_start + col_chunk_id * col_chunk_size

      # Scatter-add reads the previous accumulator value: clear it first.
      def zero_column(col_offset):
        col_slice = pl.ds(col_offset, TOKEN_SUBCHUNK)
        zero = jnp.zeros((TOKEN_SUBCHUNK,), jnp.float32)
        for token_row in range(TOKEN_BLOCK):
          accum_vmem_ref[token_row, col_slice] = zero

      plsc.parallel_loop(0, col_chunk_size, step=TOKEN_SUBCHUNK)(zero_column)

      def route_indices_slice(route_chunk):
        start = route_chunk * TOKEN_SUBCHUNK
        metadata = route_metadata_ref[pl.ds(start, TOKEN_SUBCHUNK)]
        return jnp.bitwise_and(metadata, ROUTE_INDEX_MASK)

      @functools.partial(
          pltpu.emit_pipeline,
          grid=(num_route_chunks,),
          in_specs=pl.BlockSpec(
              (pl.Indirect(TOKEN_SUBCHUNK), col_chunk_size),
              lambda route_chunk: (
                  jnp.bitwise_right_shift(route_indices_slice(route_chunk), 1),
                  col_partition_id * num_col_chunks + col_chunk_id,
              ),
          ),
          out_specs=(),
          _explicit_indices=True,
      )
      def route_pipeline(inner_step, gather_ref):
        route_chunk = inner_step.index[0]
        metadata_start = route_chunk * TOKEN_SUBCHUNK
        metadata_slice = pl.ds(metadata_start, TOKEN_SUBCHUNK)
        route_metadata = route_metadata_ref[metadata_slice]
        source_indices = jnp.bitwise_and(route_metadata, ROUTE_INDEX_MASK)
        route_destinations = jnp.bitwise_right_shift(
            route_metadata, ROUTE_INDEX_BITS
        )
        route_weights = route_weights_ref[metadata_slice]

        def weighted_route(route_lane, col_slice):
          # Moves the route's bf16 half of the gathered int32 word into the
          # high bits, which makes it a float32 of the same value.
          value_i32 = gather_ref[route_lane, col_slice]
          shift = jnp.where(
              jnp.bitwise_and(source_indices[route_lane], 1) == 0, 16, 0
          )
          shifted = jnp.bitwise_and(
              jnp.left_shift(value_i32, shift),
              jnp.int32(-65536),  # 0xFFFF0000
          )
          value_f32 = lax.bitcast_convert_type(shifted, jnp.float32)
          return value_f32 * route_weights[route_lane]

        def fixed_two_route_column_loop(col_offset):
          col_slice = pl.ds(col_offset, TOKEN_SUBCHUNK)
          feature_indices = col_offset + jnp.arange(
              TOKEN_SUBCHUNK, dtype=jnp.int32
          )
          weighted_values = [
              weighted_route(route_lane, col_slice)
              for route_lane in range(TOKEN_SUBCHUNK)
          ]
          # Routes 2i and 2i + 1 share a destination: add them before the
          # scatter.
          for route_lane in range(0, TOKEN_SUBCHUNK, 2):
            destination_indices = jnp.full_like(
                feature_indices, route_destinations[route_lane]
            )
            plsc.addupdate_scatter(
                accum_vmem_ref,
                (destination_indices, feature_indices),
                weighted_values[route_lane] + weighted_values[route_lane + 1],
            )

        def generic_column_loop(col_offset):
          col_slice = pl.ds(col_offset, TOKEN_SUBCHUNK)
          feature_indices = col_offset + jnp.arange(
              TOKEN_SUBCHUNK, dtype=jnp.int32
          )
          route_batch_size = 4
          for route_batch_start in range(0, TOKEN_SUBCHUNK, route_batch_size):
            route_lanes = range(
                route_batch_start, route_batch_start + route_batch_size
            )
            weighted_values = [
                weighted_route(route_lane, col_slice)
                for route_lane in route_lanes
            ]
            for route_lane, weighted_value in zip(route_lanes, weighted_values):
              destination_indices = jnp.full_like(
                  feature_indices, route_destinations[route_lane]
              )
              route_valid = metadata_start + route_lane < valid_route_count
              scatter_mask = jnp.broadcast_to(route_valid, (TOKEN_SUBCHUNK,))
              plsc.addupdate_scatter(
                  accum_vmem_ref,
                  (destination_indices, feature_indices),
                  weighted_value,
                  mask=scatter_mask,
              )

        @pl.when(fixed_two_routes)
        def _run_fixed_two_route_path():
          plsc.parallel_loop(0, col_chunk_size, step=TOKEN_SUBCHUNK)(
              fixed_two_route_column_loop
          )

        @pl.when(jnp.logical_not(fixed_two_routes))
        def _run_generic_path():
          plsc.parallel_loop(0, col_chunk_size, step=TOKEN_SUBCHUNK)(
              generic_column_loop
          )

      route_pipeline(x_32b_hbm_ref)

      # Convert pairs of FP32 destination rows to row-packed BF16 and write
      # four complete, tile-aligned 16-row output tiles.
      for token_subchunk_pair in range(NUM_TOKEN_SUBCHUNKS // 2):
        copies = []
        for output_buffer in range(2):
          token_subchunk = token_subchunk_pair * 2 + output_buffer
          accum_row_start = token_subchunk * TOKEN_SUBCHUNK

          def cast_column(
              col_offset,
              output_buffer=output_buffer,
              accum_row_start=accum_row_start,
          ):
            col_slice = pl.ds(col_offset, TOKEN_SUBCHUNK)
            rows_bf16 = accum_vmem_ref[
                pl.ds(accum_row_start, TOKEN_SUBCHUNK), col_slice
            ].astype(jnp.bfloat16)
            out_tile_vmem_ref[output_buffer, :, col_slice] = pltpu.bitcast(
                rows_bf16, jnp.uint32
            )

          plsc.parallel_loop(0, col_chunk_size, step=TOKEN_SUBCHUNK)(
              cast_column
          )

          output_row = (
              global_block_id * TOKEN_BLOCK + token_subchunk * TOKEN_SUBCHUNK
          )
          output_row_packed = pl.multiple_of(
              output_row // 2, TOKEN_SUBCHUNK // 2
          )
          copy = pltpu.make_async_copy(
              out_tile_vmem_ref.at[output_buffer],
              out_32b_hbm_ref.at[
                  pl.ds(output_row_packed, TOKEN_SUBCHUNK // 2),
                  pl.ds(chunk_start, col_chunk_size),
              ],
              output_sem_ref.at[output_buffer],
          )
          copy.start()
          copies.append(copy)
        for copy in copies:
          copy.wait()

    if num_col_chunks == 1:
      reduce_col_chunk(0)
    else:
      lax.fori_loop(
          0,
          num_col_chunks,
          lambda col_chunk_id, _: reduce_col_chunk(col_chunk_id),
          None,
      )

  token_block_pipeline(
      route_metadata_hbm_ref,
      route_weights_hbm_ref,
      route_counts_hbm_ref,
      scratches=(sem_ref,),
  )


def _pad_tokens(indices, topk_weights, valid_rows_mask, padded_num_tokens):
  token_padding = padded_num_tokens - indices.shape[0]
  if token_padding:
    pad = ((0, token_padding), (0, 0))
    indices = jnp.pad(indices, pad)
    topk_weights = jnp.pad(topk_weights, pad)
    valid_rows_mask = jnp.pad(valid_rows_mask, pad)
  return indices, topk_weights, valid_rows_mask


def _broadcast_counts(route_counts, num_blocks):
  return jnp.broadcast_to(
      route_counts[:, None], (num_blocks, TOKEN_SUBCHUNK)
  ).reshape(-1)


def _metadata_two_routes(
    indices, topk_weights, valid_rows_mask, padded_num_tokens
):
  """Two routes per token: routes stay in place, masked ones weigh zero.

  Every block that holds a real token reports 128 adjacent-pair routes, so it
  takes the fixed-pair path whatever the mask is; a masked route multiplies its
  (in-bounds, finite) row by a zero weight.
  """
  num_tokens = indices.shape[0]
  num_blocks = padded_num_tokens // TOKEN_BLOCK
  indices, topk_weights, valid_rows_mask = _pad_tokens(
      indices, topk_weights, valid_rows_mask, padded_num_tokens
  )
  destinations = np.repeat(
      np.arange(padded_num_tokens, dtype=np.int32) % TOKEN_BLOCK, 2
  ).reshape(padded_num_tokens, 2)
  route_metadata = jnp.bitwise_or(
      indices.astype(jnp.int32),
      jnp.asarray(destinations << ROUTE_INDEX_BITS, dtype=jnp.int32),
  ).reshape(-1)
  route_weights = jnp.where(
      valid_rows_mask, topk_weights.astype(jnp.float32), 0.0
  ).reshape(-1)
  # Blocks of padding tokens only are skipped (count zero).
  block_has_tokens = np.arange(num_blocks) * TOKEN_BLOCK < num_tokens
  route_counts = np.where(block_has_tokens, 2 * TOKEN_BLOCK, 0).astype(np.int32)
  route_counts = np.repeat(route_counts, TOKEN_SUBCHUNK)
  return route_metadata, route_weights, jnp.asarray(route_counts)


def _fix_two_route_counts(route_counts, route_destinations, num_blocks):
  """Keeps full two-route blocks without adjacent pairs off the fast path."""
  full_two_route_blocks = route_counts == 2 * TOKEN_BLOCK
  paired = route_destinations[:, : 2 * TOKEN_BLOCK].reshape(
      num_blocks, TOKEN_BLOCK, 2
  )
  adjacent_pairs = jnp.all(paired[:, :, 0] == paired[:, :, 1], axis=1)
  needs_sentinel = jnp.logical_and(
      full_two_route_blocks, jnp.logical_not(adjacent_pairs)
  )
  return route_counts + needs_sentinel.astype(jnp.int32)


def _metadata_sorted(
    indices, topk_weights, valid_rows_mask, padded_num_tokens, routes_per_token
):
  """Stable valid-first partition of every block with one key/payload sort."""
  num_blocks = padded_num_tokens // TOKEN_BLOCK
  block_size = TOKEN_BLOCK * routes_per_token
  indices, topk_weights, valid_rows_mask = _pad_tokens(
      indices, topk_weights, valid_rows_mask, padded_num_tokens
  )
  route_bits = max(1, (routes_per_token - 1).bit_length())
  token_shift = ROUTE_INDEX_BITS + route_bits
  invalid_shift = token_shift + TOKEN_BITS
  # Position of every route in its block, above the source-row bits: the key
  # order is (invalid, token, route), i.e. a stable partition by validity.
  token = np.arange(padded_num_tokens, dtype=np.int64)[:, None] % TOKEN_BLOCK
  route = np.arange(routes_per_token, dtype=np.int64)[None, :]
  position = ((token << token_shift) | (route << ROUTE_INDEX_BITS)).astype(
      np.int32
  )
  keys = jnp.bitwise_or(
      jnp.bitwise_and(indices.astype(jnp.int32), ROUTE_INDEX_MASK),
      jnp.asarray(position),
  )
  keys = jnp.where(valid_rows_mask, keys, keys | np.int32(1 << invalid_shift))
  weights = jnp.where(valid_rows_mask, topk_weights.astype(jnp.float32), 0.0)
  keys, route_weights = lax.sort(
      (
          keys.reshape(num_blocks, block_size),
          weights.reshape(num_blocks, block_size),
      ),
      dimension=1,
      is_stable=False,
      num_keys=1,
  )
  compact_valid = keys < np.int32(1 << invalid_shift)
  route_indices = jnp.bitwise_and(keys, ROUTE_INDEX_MASK)
  route_destinations = jnp.bitwise_and(
      jnp.right_shift(keys, token_shift), TOKEN_BLOCK - 1
  )
  route_destinations = jnp.where(compact_valid, route_destinations, 0)
  route_metadata = jnp.where(
      compact_valid,
      jnp.bitwise_or(
          route_indices, jnp.left_shift(route_destinations, ROUTE_INDEX_BITS)
      ),
      0,
  ).reshape(-1)
  route_counts = jnp.sum(compact_valid, axis=1, dtype=jnp.int32)
  if block_size >= 2 * TOKEN_BLOCK:
    route_counts = _fix_two_route_counts(
        route_counts, route_destinations, num_blocks
    )
  return (
      route_metadata,
      route_weights.reshape(-1),
      _broadcast_counts(route_counts, num_blocks),
  )


def _metadata_argsort(
    indices, topk_weights, valid_rows_mask, padded_num_tokens, routes_per_token
):
  """The shipped stable-argsort compaction, for wide route counts."""
  num_blocks = padded_num_tokens // TOKEN_BLOCK
  block_size = TOKEN_BLOCK * routes_per_token
  indices, topk_weights, valid_rows_mask = _pad_tokens(
      indices, topk_weights, valid_rows_mask, padded_num_tokens
  )
  indices_blocks = indices.reshape(num_blocks, block_size)
  valid_blocks = valid_rows_mask.reshape(num_blocks, block_size)
  weights_blocks = topk_weights.reshape(num_blocks, block_size)
  destination_blocks = jnp.broadcast_to(
      jnp.repeat(jnp.arange(TOKEN_BLOCK, dtype=jnp.int32), routes_per_token),
      indices_blocks.shape,
  )
  route_order = jnp.argsort(~valid_blocks, axis=1, stable=True)
  compact_valid = jnp.take_along_axis(valid_blocks, route_order, axis=1)
  route_indices = jnp.take_along_axis(indices_blocks, route_order, axis=1)
  route_destinations = jnp.take_along_axis(
      destination_blocks, route_order, axis=1
  )
  route_weights = jnp.take_along_axis(weights_blocks, route_order, axis=1)
  route_indices = jnp.where(compact_valid, route_indices, 0).astype(jnp.int32)
  route_destinations = jnp.where(compact_valid, route_destinations, 0).astype(
      jnp.int32
  )
  route_metadata = jnp.bitwise_or(
      route_indices, jnp.left_shift(route_destinations, ROUTE_INDEX_BITS)
  ).reshape(-1)
  route_weights = jnp.where(compact_valid, route_weights, 0).reshape(-1)
  route_weights = route_weights.astype(jnp.float32)
  route_counts = jnp.sum(valid_blocks, axis=1, dtype=jnp.int32)
  if block_size >= 2 * TOKEN_BLOCK:
    route_counts = _fix_two_route_counts(
        route_counts, route_destinations, num_blocks
    )
  return route_metadata, route_weights, _broadcast_counts(route_counts, num_blocks)


def _xla_fallback(x, indices, topk_weights, valid_rows_mask):
  gathered = x[indices].astype(jnp.float32)
  weighted = gathered * topk_weights.astype(jnp.float32)[..., None]
  weighted = jnp.where(valid_rows_mask[..., None], weighted, 0.0)
  return jnp.sum(weighted, axis=1, dtype=jnp.float32).astype(x.dtype)


def _emulate_kernel(x, route_metadata, route_weights, route_counts, num_blocks):
  """Plain-JAX model of the SparseCore kernel, used only off the TPU.

  The SparseCore kernel does not run in CPU interpret mode, so off the TPU the
  same route metadata is reduced with the kernel's semantics instead: routes
  below the block's count (all of the first 128 on the fixed-pair path) are
  gathered, weighted and added into their destination token.
  """
  block_size = route_metadata.shape[0] // num_blocks
  metadata = route_metadata.reshape(num_blocks, block_size)
  weights = route_weights.reshape(num_blocks, block_size)
  counts = route_counts.reshape(num_blocks, TOKEN_SUBCHUNK)[:, :1]
  processed = pl.cdiv(counts, TOKEN_SUBCHUNK) * TOKEN_SUBCHUNK
  slot = jnp.arange(block_size, dtype=jnp.int32)[None, :]
  active = jnp.where(counts == 2 * TOKEN_BLOCK, slot < processed, slot < counts)
  source = jnp.bitwise_and(metadata, ROUTE_INDEX_MASK)
  destination = jnp.right_shift(metadata, ROUTE_INDEX_BITS)
  destination = destination + TOKEN_BLOCK * jnp.arange(num_blocks)[:, None]
  values = x[source.reshape(-1)].astype(jnp.float32)
  values = values * jnp.where(active, weights, 0.0).reshape(-1, 1)
  out = jnp.zeros((num_blocks * TOKEN_BLOCK, x.shape[1]), jnp.float32)
  out = out.at[destination.reshape(-1)].add(values)
  return out.astype(jnp.bfloat16)


def run(x, indices, topk_weights, valid_rows_mask):
  num_tokens, routes_per_token = indices.shape
  num_rows, hidden_size = x.shape
  hw = _hardware()
  if not _supported(x, routes_per_token, hw):
    return _xla_fallback(x, indices, topk_weights, valid_rows_mask)

  num_cores = hw.sc_cores * hw.sc_subcores
  num_column_partitions = _num_column_partitions(
      hidden_size, num_cores, hw.num_lanes
  )
  num_row_partitions = num_cores // num_column_partitions

  # SparseCore row-packing views BF16 as pairs of rows; fewer than a tile of
  # row pairs are also padded to one.
  padded_num_rows = max(num_rows + num_rows % 2, 2 * hw.num_sublanes)
  if padded_num_rows != num_rows:
    x = jnp.pad(x, ((0, padded_num_rows - num_rows), (0, 0)))

  token_alignment = num_row_partitions * TOKEN_BLOCK
  padded_num_tokens = pl.cdiv(num_tokens, token_alignment) * token_alignment

  route_bits = max(1, (routes_per_token - 1).bit_length())
  if routes_per_token == 2:
    route_metadata, route_weights, route_counts = _metadata_two_routes(
        indices, topk_weights, valid_rows_mask, padded_num_tokens
    )
  elif ROUTE_INDEX_BITS + route_bits + TOKEN_BITS + 1 <= 31:
    route_metadata, route_weights, route_counts = _metadata_sorted(
        indices, topk_weights, valid_rows_mask, padded_num_tokens,
        routes_per_token,
    )
  else:
    route_metadata, route_weights, route_counts = _metadata_argsort(
        indices, topk_weights, valid_rows_mask, padded_num_tokens,
        routes_per_token,
    )

  if not _on_tpu():
    num_blocks = padded_num_tokens // TOKEN_BLOCK
    return _emulate_kernel(
        x, route_metadata, route_weights, route_counts, num_blocks
    )[:num_tokens]

  col_size = hidden_size // num_column_partitions
  col_chunk_size = _col_chunk_size(col_size, routes_per_token, hw)
  blocks_per_row_partition = padded_num_tokens // token_alignment
  vector_mesh = plsc.VectorSubcoreMesh(
      num_cores=hw.sc_cores,
      num_subcores=hw.sc_subcores,
      core_axis_name="core",
      subcore_axis_name="subcore",
  )
  out = pl.kernel(
      functools.partial(
          _main_kernel,
          core_axis_name=vector_mesh.core_axis_name,
          subcore_axis_name=vector_mesh.subcore_axis_name,
          num_column_partitions=num_column_partitions,
          num_col_chunks=col_size // col_chunk_size,
          blocks_per_row_partition=blocks_per_row_partition,
          routes_per_token=routes_per_token,
      ),
      out_type=jax.ShapeDtypeStruct(
          (padded_num_tokens, hidden_size), jnp.bfloat16
      ),
      scratch_types=(
          # FP32 accumulator of one destination block.
          pltpu.VMEM((TOKEN_BLOCK, col_chunk_size), jnp.float32),
          # Two row-packed bf16 output tiles, double-buffered for the DMA.
          pltpu.VMEM((2, TOKEN_SUBCHUNK // 2, col_chunk_size), jnp.uint32),
          pltpu.SemaphoreType.DMA((2,)),
      ),
      compiler_params=pltpu.CompilerParams(
          use_tc_tiling_on_sc=True,
          disable_bounds_checks=True,
          needs_layout_passes=True,
      ),
      mesh=vector_mesh,
      name="sc_ragged_gather_reduce",
  )(x, route_metadata, route_weights, route_counts)
  return out[:num_tokens]

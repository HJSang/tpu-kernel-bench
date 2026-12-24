"""Ragged gather-reduce (MoE combine) on TPU v7x SparseCore.

Destination-major SparseCore kernel in the style of the upstream Tokamax
kernel: every vector subcore owns a column slice and a range of 64-token
destination blocks, gathers each valid route's row slice once (as int32 row
pairs of the row-packed bf16 source) and accumulates in float32.

Differences from upstream:
  * Blocks in which every token has exactly two valid routes (pair k of the
    compacted routes belongs to token k) take a fast path that writes the sum
    of the two weighted rows with a plain vector store instead of an indexed
    scatter-add, and skips clearing the accumulator.
  * All other blocks take the generic scatter-add path.
"""

import functools

import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc
import jax.numpy as jnp

LANES = 16  # SparseCore lanes; routes per gather and tokens per output tile.
NUM_TOKEN_SUBCHUNKS = 4
TOKEN_BLOCK = LANES * NUM_TOKEN_SUBCHUNKS  # 64 destination tokens per block.
ROUTE_INDEX_BITS = 20
ROUTE_INDEX_MASK = (1 << ROUTE_INDEX_BITS) - 1
MAX_SOURCE_ROWS = 1 << ROUTE_INDEX_BITS
# Route count that selects the exact-pairs fast path (only reported by the
# wrapper when pair k of the compacted routes belongs to token k).
PAIR_COUNT = 2 * TOKEN_BLOCK

# TPU v7x: 2 SparseCores x 16 vector subcores, 16 lanes, 512 KiB VMEM each.
SC_CORES = 2
SC_SUBCORES = 16
SC_VMEM_BYTES = 512 * 1024
TC_LANES = 128
TC_SUBLANES = 8


def _num_column_partitions(hidden_size, num_cores):
  preferred_num_stages = 4
  ncp = 1
  while (
      num_cores % (ncp * 2) == 0
      and hidden_size % (TC_LANES * ncp * 2) == 0
      and hidden_size // (ncp * 2 * TC_LANES) >= preferred_num_stages
  ):
    ncp *= 2
  if ncp >= 2 and hidden_size <= 1024 * (ncp // 2):
    ncp //= 2
  return ncp


def _subcore_vmem_bytes(col_chunk_size, routes_per_token):
  tile_words = TC_SUBLANES * TC_LANES
  round_up = lambda words: pl.cdiv(words, tile_words) * tile_words
  words = (
      TOKEN_BLOCK * col_chunk_size
      + 2 * (LANES // 2) * col_chunk_size
      + 2 * LANES * col_chunk_size
      + 2 * (2 * round_up(TOKEN_BLOCK * routes_per_token) + round_up(LANES))
  )
  return 4 * words


def _select_col_chunk_size(col_size, routes_per_token):
  for num_col_chunks in range(1, col_size // TC_LANES + 1):
    chunk_size, remainder = divmod(col_size, num_col_chunks)
    if (
        not remainder
        and chunk_size % TC_LANES == 0
        and _subcore_vmem_bytes(chunk_size, routes_per_token) <= SC_VMEM_BYTES
    ):
      return chunk_size
  return None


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
    num_column_partitions,
    num_col_chunks,
    blocks_per_row_partition,
    routes_per_token,
):
  core_id = jax.lax.axis_index(("core", "subcore"))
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
          pl.BlockSpec((LANES,), metadata_block_index),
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
    exact_pairs = valid_route_count == PAIR_COUNT
    num_route_chunks = pl.cdiv(valid_route_count, LANES)

    def reduce_col_chunk(col_chunk_id):
      chunk_start = col_start + col_chunk_id * col_chunk_size

      # The generic path scatter-adds into the accumulator, so it starts from a
      # cleared block (which also supplies the zeros of tokens with no route).
      # The exact-pairs path overwrites every row instead.
      def zero_column(col_offset):
        col_slice = pl.ds(col_offset, LANES)
        zero = jnp.zeros((LANES,), jnp.float32)
        for token_row in range(TOKEN_BLOCK):
          accum_vmem_ref[token_row, col_slice] = zero

      @pl.when(jnp.logical_not(exact_pairs))
      def _clear_accumulator():
        plsc.parallel_loop(0, col_chunk_size, step=LANES)(zero_column)

      def route_indices_slice(route_chunk):
        start = route_chunk * LANES
        metadata = route_metadata_ref[pl.ds(start, LANES)]
        return jnp.bitwise_and(metadata, ROUTE_INDEX_MASK)

      @functools.partial(
          pltpu.emit_pipeline,
          grid=(num_route_chunks,),
          in_specs=pl.BlockSpec(
              (pl.Indirect(LANES), col_chunk_size),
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
        metadata_start = route_chunk * LANES
        metadata_slice = pl.ds(metadata_start, LANES)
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
          value_f32 = jax.lax.bitcast_convert_type(shifted, jnp.float32)
          return value_f32 * route_weights[route_lane]

        def exact_pairs_column_loop(col_offset):
          col_slice = pl.ds(col_offset, LANES)
          weighted_values = [
              weighted_route(route_lane, col_slice)
              for route_lane in range(LANES)
          ]
          # Routes 2i and 2i + 1 of this chunk are the two routes of token
          # 8 * route_chunk + i: its row is their sum, stored once.
          first_token = route_chunk * (LANES // 2)
          for pair in range(LANES // 2):
            accum_vmem_ref[first_token + pair, col_slice] = (
                weighted_values[2 * pair] + weighted_values[2 * pair + 1]
            )

        def generic_column_loop(col_offset):
          col_slice = pl.ds(col_offset, LANES)
          feature_indices = col_offset + jnp.arange(LANES, dtype=jnp.int32)
          route_batch_size = 4
          for route_batch_start in range(0, LANES, route_batch_size):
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
              scatter_mask = jnp.broadcast_to(route_valid, (LANES,))
              plsc.addupdate_scatter(
                  accum_vmem_ref,
                  (destination_indices, feature_indices),
                  weighted_value,
                  mask=scatter_mask,
              )

        @pl.when(exact_pairs)
        def _run_exact_pairs_path():
          plsc.parallel_loop(0, col_chunk_size, step=LANES)(
              exact_pairs_column_loop
          )

        @pl.when(jnp.logical_not(exact_pairs))
        def _run_generic_path():
          plsc.parallel_loop(0, col_chunk_size, step=LANES)(
              generic_column_loop
          )

      route_pipeline(x_32b_hbm_ref)

      # Convert pairs of FP32 destination rows to row-packed BF16 and write
      # four complete, tile-aligned 16-row output tiles.
      for token_subchunk_pair in range(NUM_TOKEN_SUBCHUNKS // 2):
        copies = []
        for output_buffer in range(2):
          token_subchunk = token_subchunk_pair * 2 + output_buffer
          accum_row_start = token_subchunk * LANES

          def cast_column(
              col_offset,
              output_buffer=output_buffer,
              accum_row_start=accum_row_start,
          ):
            col_slice = pl.ds(col_offset, LANES)
            rows_bf16 = accum_vmem_ref[
                pl.ds(accum_row_start, LANES), col_slice
            ].astype(jnp.bfloat16)
            out_tile_vmem_ref[output_buffer, :, col_slice] = pltpu.bitcast(
                rows_bf16, jnp.uint32
            )

          plsc.parallel_loop(0, col_chunk_size, step=LANES)(cast_column)

          output_row = global_block_id * TOKEN_BLOCK + token_subchunk * LANES
          output_row_packed = pl.multiple_of(output_row // 2, LANES // 2)
          copy = pltpu.make_async_copy(
              out_tile_vmem_ref.at[output_buffer],
              out_32b_hbm_ref.at[
                  pl.ds(output_row_packed, LANES // 2),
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
      jax.lax.fori_loop(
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


def _route_metadata(indices, topk_weights, valid_rows_mask, padded_num_tokens):
  """Compacts the valid routes of every 64-token block to its front (stably).

  Returns int32 `source_row | destination << 20` and float32 weights (both zero
  for invalid routes), and 16 copies per block of the number of routes the
  kernel processes. A count of exactly 128 selects the exact-pairs path and is
  only reported when compacted routes 2k and 2k + 1 both belong to token k.
  """
  num_tokens, routes_per_token = indices.shape
  token_padding = padded_num_tokens - num_tokens
  if token_padding:
    pad = ((0, token_padding), (0, 0))
    indices = jnp.pad(indices, pad)
    topk_weights = jnp.pad(topk_weights, pad)
    valid_rows_mask = jnp.pad(valid_rows_mask, pad)

  num_blocks = padded_num_tokens // TOKEN_BLOCK
  block_size = TOKEN_BLOCK * routes_per_token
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
  if block_size > PAIR_COUNT:
    # With more than two routes per token, 128 valid routes need not be two
    # per token. Such a block exposes one already-zero compacted slot as a
    # harmless sentinel, so that it takes the generic path.
    pair_tokens = jnp.repeat(jnp.arange(TOKEN_BLOCK, dtype=jnp.int32), 2)
    exact_pairs = jnp.all(
        route_destinations[:, :PAIR_COUNT] == pair_tokens[None, :], axis=1
    )
    needs_sentinel = jnp.logical_and(
        route_counts == PAIR_COUNT, jnp.logical_not(exact_pairs)
    )
    route_counts += needs_sentinel.astype(jnp.int32)
  # With exactly two routes per token, 128 valid routes are all of them, in
  # token order: compaction is the identity and pair k belongs to token k.
  route_counts = jnp.broadcast_to(
      route_counts[:, None], (num_blocks, LANES)
  ).reshape(-1)
  return route_metadata, route_weights, route_counts


def _xla_reference(x, indices, topk_weights, valid_rows_mask):
  gathered = x[indices].astype(jnp.float32)
  weighted = gathered * topk_weights.astype(jnp.float32)[..., None]
  weighted = jnp.where(valid_rows_mask[..., None], weighted, 0.0)
  return jnp.sum(weighted, axis=1, dtype=jnp.float32).astype(x.dtype)


def run(x, indices, topk_weights, valid_rows_mask):
  num_rows, hidden_size = x.shape
  num_tokens, routes_per_token = indices.shape
  num_subcores = SC_CORES * SC_SUBCORES

  supported = (
      jax.default_backend() == "tpu"
      and x.dtype == jnp.bfloat16
      and hidden_size % TC_LANES == 0
      and num_rows + num_rows % 2 <= MAX_SOURCE_ROWS
      and _select_col_chunk_size(TC_LANES, routes_per_token) is not None
  )
  if not supported:
    # Off the TPU (no SparseCore) and for shapes the kernel does not cover.
    return _xla_reference(x, indices, topk_weights, valid_rows_mask)

  num_column_partitions = _num_column_partitions(hidden_size, num_subcores)
  num_row_partitions = num_subcores // num_column_partitions

  # SparseCore row-packing views BF16 as pairs of rows; fewer than a tile of
  # row pairs is padded to one.
  padded_num_rows = max(num_rows + num_rows % 2, 2 * TC_SUBLANES)
  if padded_num_rows != num_rows:
    x = jnp.pad(x, ((0, padded_num_rows - num_rows), (0, 0)))

  token_alignment = num_row_partitions * TOKEN_BLOCK
  padded_num_tokens = pl.cdiv(num_tokens, token_alignment) * token_alignment
  route_metadata, route_weights, route_counts = _route_metadata(
      indices, topk_weights, valid_rows_mask, padded_num_tokens
  )

  col_size = hidden_size // num_column_partitions
  col_chunk_size = _select_col_chunk_size(col_size, routes_per_token)
  blocks_per_row_partition = padded_num_tokens // token_alignment
  vector_mesh = plsc.VectorSubcoreMesh(
      num_cores=SC_CORES,
      num_subcores=SC_SUBCORES,
      core_axis_name="core",
      subcore_axis_name="subcore",
  )
  out = pl.kernel(
      functools.partial(
          _main_kernel,
          num_column_partitions=num_column_partitions,
          num_col_chunks=col_size // col_chunk_size,
          blocks_per_row_partition=blocks_per_row_partition,
          routes_per_token=routes_per_token,
      ),
      out_type=jax.ShapeDtypeStruct(
          (padded_num_tokens, hidden_size), jnp.bfloat16
      ),
      scratch_types=(
          pltpu.VMEM((TOKEN_BLOCK, col_chunk_size), jnp.float32),
          pltpu.VMEM((2, LANES // 2, col_chunk_size), jnp.uint32),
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
  if padded_num_tokens != num_tokens:
    out = out[:num_tokens]
  return out

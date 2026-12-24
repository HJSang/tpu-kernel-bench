# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""SparseCore MoE combine, adapted from Tokamax's ragged_gather_reduce
pallas_mosaic_tpu_kernel (9f1e8fb69d5d59a2235e7c80e01e1db34cb26928).
Uses local route compaction and row updates, or direct pair reduction.
"""
import functools

import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc
import jax.numpy as jnp

BLOCK = 64
LANES = 16
ROW_BITS = 20
ROW_MASK = (1 << ROW_BITS) - 1


def _decode(words, weights):
    # A gather returns the two BF16 rows sharing a 32-bit word. Move
    # the requested half to the FP32 exponent/significand position.
    shifts = 16 - ((words & 1) << 4)
    # Also clear the source bits for masked pairs and ragged tail lanes.
    return shifts, jnp.where(weights == 0, 0, -65536)


def _pack_rows(even, odd):
    pair = plsc.pack(even, odd, format=plsc.PackFormat.INTERLEAVED)
    return plsc.bitcast(pair, jnp.uint32)


def _weighted(packed, shift, weight, mask):
    bits = (packed << shift) & mask
    return jax.lax.bitcast_convert_type(bits, jnp.float32) * weight


def _pairs(x, rows, weights, out, row_buf, weight_buf, sems, tile, *, ncols):
    # Keep a partition's metadata resident for a single long gather pipeline.
    part = jax.lax.axis_index(('core', 'subcore'))
    first = (part // ncols) * row_buf.size
    col = part % ncols
    width = tile.shape[-1]
    sl = pl.ds(first, row_buf.size)
    a = pltpu.async_copy(rows.at[sl], row_buf, sems.at[0])
    b = pltpu.async_copy(weights.at[sl], weight_buf, sems.at[1])
    a.wait()
    b.wait()
    out32 = out.bitcast(jnp.uint32)

    def gather_indices(i):
        return row_buf[pl.ds(i * LANES, LANES)] >> 1, col

    @functools.partial(
        pltpu.emit_pipeline,
        grid=(row_buf.size // LANES,),
        in_specs=pl.BlockSpec((pl.Indirect(LANES), width), gather_indices),
        out_specs=(),
        _explicit_indices=True,
    )
    def pairs_pipeline(step, data):
        i = step.index[0]
        span = pl.ds(i * LANES, LANES)
        w = weight_buf[span]
        shifts, masks = _decode(row_buf[span], w)
        # Two gathers of 16 routes fill one 16-token output tile.
        offset = (i % 2) * 4
        buf = (i // 2) % 4

        for base in range(0, LANES, 4):
            @plsc.parallel_loop(0, width, step=128)
            def columns(c):
                updates = []
                for off in range(0, 128, LANES):
                    s = pl.ds(c + off, LANES)
                    v = [_weighted(data[r, s], shifts[r], w[r], masks[r])
                         for r in range(base, base + 4)]
                    updates.append((s, _pack_rows(v[0] + v[1], v[2] + v[3])))
                for s, value in updates:
                    tile[buf, offset + base // 4, s] = value

        @pl.when(i % 2 == 1)
        def store():
            start = pl.multiple_of(first // 4 + (i // 2) * 8, 8)
            dst = out32.at[pl.ds(start, 8), pl.ds(col * width, width)]
            copy = pltpu.async_copy(tile.at[buf], dst, sem=None)

            # A push-stream wait fences all outstanding HBM writes.
            @pl.when((buf == 3) | (i == row_buf.size // LANES - 1))
            def flush():
                copy.wait()

    pairs_pipeline(x.bitcast(jnp.int32))


def _compact(routes, weights, packed, packed_weights):
    # Compress in order. The tail of the final gather must also have safe
    # indices and zero contributions, even when only one route was valid.
    def append(i, count):
        src = pl.ds(i * LANES, LANES)
        dst = pl.ds(count, LANES)
        words = routes[src]
        valid = words >= 0
        plsc.store_compressed(packed.at[dst], words, mask=valid)
        plsc.store_compressed(packed_weights.at[dst], weights[src], mask=valid)
        return count + plsc.all_reduce_population_count(valid)[0]

    n = jax.lax.fori_loop(0, routes.size // LANES, append, jnp.int32(0))
    packed[pl.ds(n, LANES)] = jnp.zeros((LANES,), jnp.int32)
    packed_weights[pl.ds(n, LANES)] = jnp.zeros((LANES,), jnp.float32)
    return n


def _ragged(x, routes, weights, out, packed, packed_weights, acc, tile,
            *, ncols, blocks):
    part = jax.lax.axis_index(('core', 'subcore'))
    col = part % ncols
    first = (part // ncols) * blocks
    width = acc.shape[1]
    size = packed.size - LANES
    out32 = out.bitcast(jnp.uint32)
    x32 = x.bitcast(jnp.int32)

    @functools.partial(
        pltpu.emit_pipeline,
        grid=(blocks,),
        in_specs=(pl.BlockSpec((size,), lambda i: (first + i,)),
                  pl.BlockSpec((size,), lambda i: (first + i,))),
        out_specs=(),
        _explicit_indices=True,
    )
    def block_pipeline(step, route_ref, weight_ref):
        block = first + step.index[0]
        n = _compact(route_ref, weight_ref, packed, packed_weights)

        @plsc.parallel_loop(0, width, step=LANES)
        def clear(c):
            for r in range(BLOCK):
                acc[r, pl.ds(c, LANES)] = jnp.zeros((LANES,), jnp.float32)

        def gather_indices(i):
            return (packed[pl.ds(i * LANES, LANES)] & ROW_MASK) >> 1, col

        @functools.partial(
            pltpu.emit_pipeline,
            grid=(pl.cdiv(n, LANES),),
            in_specs=pl.BlockSpec((pl.Indirect(LANES), width), gather_indices),
            out_specs=(),
            _explicit_indices=True,
        )
        def gather_pipeline(inner, data):
            span = pl.ds(inner.index[0] * LANES, LANES)
            words = packed[span]
            dest = words >> ROW_BITS
            w = packed_weights[span]
            shifts, masks = _decode(words, w)

            # Issue a group of loads before the atomic stores. All lanes
            # in one vector update consecutive columns of the same token.
            for base in range(0, LANES, 4):
                @plsc.parallel_loop(0, width, step=128)
                def columns(c):
                    updates = []
                    for r in range(base, base + 4):
                        for off in range(0, 128, LANES):
                            s = pl.ds(c + off, LANES)
                            v = _weighted(data[r, s], shifts[r], w[r], masks[r])
                            updates.append((r, s, v))
                    for r, s, v in updates:
                        plsc.addupdate(acc.at[dest[r], s], v)

        gather_pipeline(x32)

        for group in range(2):
            copies = []
            for buf in range(2):
                start = (group * 2 + buf) * LANES

                @plsc.parallel_loop(0, width, step=LANES)
                def convert(c):
                    s = pl.ds(c, LANES)
                    for r in range(8):
                        row = start + 2 * r
                        tile[buf, r, s] = _pack_rows(acc[row, s], acc[row + 1, s])

                row = pl.multiple_of((block * BLOCK + start) // 2, 8)
                dst = out32.at[pl.ds(row, 8), pl.ds(col * width, width)]
                copies.append(pltpu.async_copy(tile.at[buf], dst, sem=None))
            for copy in copies:
                copy.wait()

    block_pipeline(routes, weights)


def _cpu(x, words, weights, k):
    # SparseCore vector instructions aren't emulated by TPU interpret mode.
    # Exercise the same metadata and row-pair math in JAX.
    bits = jax.lax.bitcast_convert_type(x, jnp.uint16).astype(jnp.int32)
    packed = bits[::2] | (bits[1::2] << 16)
    weights = jnp.where(words >= 0, weights, 0)
    words = jnp.maximum(words, 0)
    rows = words & ROW_MASK
    shifts, masks = _decode(rows, weights)
    v = _weighted(packed[rows >> 1], shifts[:, None], weights[:, None],
                  masks[:, None])
    if k == 2:
        return (v[::2] + v[1::2]).astype(x.dtype)
    dest = (jnp.arange(words.size) // (BLOCK * k)) * BLOCK + (words >> ROW_BITS)
    sums = jnp.zeros((words.size // k, x.shape[1]), jnp.float32)
    return sums.at[dest].add(v).astype(x.dtype)


def run(x, indices, topk_weights, valid_rows_mask):
    tokens, k = indices.shape
    nrows, hidden = x.shape
    padded_rows = max(16, nrows + nrows % 2)
    if nrows != padded_rows:
        x = jnp.pad(x, ((0, padded_rows - nrows), (0, 0)))
    # Each subcore handles at most 1024 channels on the benchmark shapes.
    # The ragged path then uses 256 KiB for accumulation, 128 KiB for
    # ping-pong gathers, 64 KiB for output and <=24 KiB for metadata.
    ncols = 1
    while hidden // ncols > 1024 and hidden % (256 * ncols) == 0:
        ncols *= 2
    width = hidden // ncols
    on_tpu = jax.default_backend() == 'tpu'
    if on_tpu:
        mesh = plsc.VectorSubcoreMesh(core_axis_name='core', subcore_axis_name='subcore')
    partitions = mesh.size // ncols if on_tpu else 1
    alignment = partitions * (16 if k == 2 else BLOCK)
    nt = pl.cdiv(tokens, alignment) * alignment
    if k == 2:
        words = indices
        weights = jnp.where(valid_rows_mask, topk_weights, 0)
    else:
        # Negative words only occur in the metadata before compression.
        # Every DMA uses an in-bounds source row.
        dest = (jnp.arange(tokens, dtype=jnp.int32) % BLOCK) << ROW_BITS
        words = jnp.where(valid_rows_mask, indices | dest[:, None], -1)
        weights = topk_weights
    if nt != tokens:
        words = jnp.pad(words, ((0, nt - tokens), (0, 0)),
                        constant_values=0 if k == 2 else -1)
        weights = jnp.pad(weights, ((0, nt - tokens), (0, 0)))
    words = words.reshape(-1)
    weights = weights.reshape(-1).astype(jnp.float32)

    if not on_tpu:
        return _cpu(x, words, weights, k)[:tokens]

    if k == 2:
        size = nt * k // partitions
        kernel = functools.partial(_pairs, ncols=ncols)
        scratch = (pltpu.VMEM((size,), jnp.int32),
                   pltpu.VMEM((size,), jnp.float32),
                   pltpu.SemaphoreType.DMA((2,)),
                   pltpu.VMEM((4, 8, width), jnp.uint32))
    else:
        kernel = functools.partial(_ragged, ncols=ncols, blocks=nt // alignment)
        scratch = (pltpu.VMEM((BLOCK * k + LANES,), jnp.int32),
                   pltpu.VMEM((BLOCK * k + LANES,), jnp.float32),
                   pltpu.VMEM((BLOCK, width), jnp.float32),
                   pltpu.VMEM((2, 8, width), jnp.uint32))
    out = pl.kernel(
        kernel, out_type=jax.ShapeDtypeStruct((nt, hidden), x.dtype),
        scratch_types=scratch, mesh=mesh,
        compiler_params=pltpu.CompilerParams(
            use_tc_tiling_on_sc=True, needs_layout_passes=False,
            disable_bounds_checks=True),
        name='sc_combine',
    )(x, words, weights)
    return out[:tokens]

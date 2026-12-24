# Copyright 2026 Google LLC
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
"""SparseCore MoE combine, adapted from Tokamax's ragged_gather_reduce.

Use the TensorCore BF16 layout in HBM. Each gathered int32 contains the
same channel of two consecutive source rows. A vector subcore owns a whole
rectangle of the result, including every route contributing to it.
"""

import functools

import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc
import jax.numpy as jnp


_LANES = 16
_BLOCK = 64
_PAIR_INDEX = (1 << 19) - 1
_INVALID = 1 << 30


def _metadata(indices, weights, valid):
    # Bits 0..18 index the word, bit 19 selects its low half. For general
    # fan-in, bits 24..29 are the token in the block and bits 20..23 order
    # its routes (at most ten here). Valid keys precede every invalid key.
    n, k = indices.shape
    meta = (indices >> 1) | (((~indices) & 1) << 19)
    weights = jnp.where(valid, weights, 0).astype(jnp.float32)
    if k == 2:
        return jnp.where(valid, meta, _INVALID).reshape(-1), weights.reshape(-1), None

    shape = (n // _BLOCK, _BLOCK * k)
    ordinal = jnp.arange(_BLOCK * k, dtype=jnp.int32)
    tag = ((ordinal // k) << 24) | (((ordinal % k) & 15) << 20)
    valid = valid.reshape(shape)
    keys = jnp.where(valid, meta.reshape(shape) | tag, _INVALID)
    keys, weights = jax.lax.sort_key_val(
        keys, weights.reshape(shape), dimension=1, is_stable=False
    )
    counts = jnp.sum(valid, axis=1, dtype=jnp.int32)
    counts = jnp.broadcast_to(counts[:, None], (shape[0], _LANES))
    return keys.reshape(-1), weights.reshape(-1), counts.reshape(-1)


def _decode(meta):
    # For an invalid lane, clear the entire word, even if x[0] is nonfinite.
    shift = (meta >> 15) & 16
    keep = jnp.where(meta == _INVALID, jnp.int32(0), jnp.int32(-65536))
    return shift, keep


def _unpack(word, shift, keep):
    return jax.lax.bitcast_convert_type((word << shift) & keep, jnp.float32)


def _gather_spec(meta_ref, column, width):
    def index(chunk):
        meta = meta_ref[pl.ds(chunk * _LANES, _LANES)]
        return meta & _PAIR_INDEX, column

    return pl.BlockSpec((pl.Indirect(_LANES), width), index)


def _two_routes(x, meta, weights, mesh, parts, n):
    # Load the subcore's entire route list once. Every two consecutive
    # 16-route gathers fill one 16-token output tile.
    hidden = x.shape[1]
    width = hidden // parts
    per_core = n // (mesh.size // parts)
    steps = 2 * per_core // _LANES

    @pl.kernel(
        mesh=mesh,
        out_type=jax.ShapeDtypeStruct((n, hidden), x.dtype),
        scratch_types=(
            pltpu.VMEM((2 * per_core,), jnp.int32),
            pltpu.VMEM((2 * per_core,), jnp.float32),
            pltpu.SemaphoreType.DMA((2,)),
        ),
        compiler_params=pltpu.CompilerParams(
            use_tc_tiling_on_sc=True, disable_bounds_checks=True,
        ),
        name="combine_route_pairs",
    )
    def kernel(x_hbm, keys_hbm, weights_hbm, out_hbm, keys, scales, sem):
        pid = jax.lax.axis_index(("core", "subcore"))
        row, col = pid // parts, pid % parts
        slab = pl.ds(row * (2 * per_core), 2 * per_core)
        copy_i = pltpu.async_copy(keys_hbm.at[slab], keys, sem.at[0])
        copy_w = pltpu.async_copy(weights_hbm.at[slab], scales, sem.at[1])
        copy_i.wait()
        copy_w.wait()

        @functools.partial(
            pltpu.emit_pipeline,
            grid=(steps,),
            in_specs=_gather_spec(keys, col, width),
            out_specs=pl.BlockSpec(
                (8, width), lambda i: (row * (steps // 2) + i // 2, col)
            ),
            output_wait_read_only=True,
            _explicit_indices=True,
        )
        def combine(step, gathered, out):
            i = step.index[0]
            routes = pl.ds(i * _LANES, _LANES)
            shifts, masks = _decode(keys[routes])
            w = scales[routes]
            first = (i & 1) * 4

            def columns(start):
                # Four independent groups, each producing a packed pair of
                # token rows. No partial sums leave the vector registers.
                for g in range(4):
                    for offset in range(0, 64, _LANES):
                        cols = pl.ds(start + offset, _LANES)
                        terms = [
                            _unpack(gathered[r, cols], shifts[r], masks[r]) * w[r]
                            for r in range(4 * g, 4 * g + 4)
                        ]
                        pair = jnp.stack((terms[0] + terms[1], terms[2] + terms[3]))
                        out[pl.ds(first + g, 1), cols] = pltpu.bitcast(
                            pair.astype(jnp.bfloat16), jnp.uint32
                        )

            plsc.parallel_loop(0, width, step=64)(columns)

        combine(x_hbm.bitcast(jnp.int32), out_hbm.bitcast(jnp.uint32))

    return kernel(x, meta, weights)


def _ragged(x, meta, weights, counts, mesh, parts, n, k):
    hidden = x.shape[1]
    width = hidden // parts
    blocks = n // (_BLOCK * (mesh.size // parts))
    capacity = k * _BLOCK

    @pl.kernel(
        mesh=mesh,
        out_type=jax.ShapeDtypeStruct((n, hidden), x.dtype),
        scratch_types=(
            pltpu.VMEM((_BLOCK, width), jnp.float32),
            pltpu.VMEM((2, 8, width), jnp.uint32),
            pltpu.SemaphoreType.DMA((2,)),
        ),
        compiler_params=pltpu.CompilerParams(
            use_tc_tiling_on_sc=True, disable_bounds_checks=True,
        ),
        name="combine_sparse_routes",
    )
    def kernel(x_hbm, meta_hbm, weights_hbm, counts_hbm, out_hbm, acc, tiles, sem):
        pid = jax.lax.axis_index(("core", "subcore"))
        row, col = pid // parts, pid % parts
        source = x_hbm.bitcast(jnp.int32)
        result = out_hbm.bitcast(jnp.uint32)

        def block_index(i):
            return (row * blocks + i,)

        @functools.partial(
            pltpu.emit_pipeline,
            grid=(blocks,),
            in_specs=(
                pl.BlockSpec((capacity,), block_index),
                pl.BlockSpec((capacity,), block_index),
                pl.BlockSpec((_LANES,), block_index),
            ),
            out_specs=(),
            _explicit_indices=True,
        )
        def block(step, keys, scales, sizes, out_sem):
            block_id = row * blocks + step.index[0]
            count = sizes[...][0]

            def clear(start):
                for t in range(_BLOCK):
                    acc[t, pl.ds(start, _LANES)] = jnp.zeros((_LANES,), jnp.float32)

            plsc.parallel_loop(0, width, step=_LANES)(clear)

            @pl.when(count > 0)
            def reduce_routes():
                @functools.partial(
                    pltpu.emit_pipeline,
                    grid=(pl.cdiv(count, _LANES),),
                    in_specs=_gather_spec(keys, col, width),
                    out_specs=(),
                    _explicit_indices=True,
                )
                def accumulate(inner, gathered):
                    routes = pl.ds(inner.index[0] * _LANES, _LANES)
                    words = keys[routes]
                    dst = (words >> 24) & (_BLOCK - 1)
                    shifts, masks = _decode(words)
                    w = scales[routes]

                    def columns(start):
                        # SC iota is limited to one register. Reuse the same
                        # 64 consecutive feature indices for all 16 routes.
                        base = start + jnp.arange(_LANES, dtype=jnp.int32)
                        features = jnp.stack([base + i for i in range(0, 64, _LANES)])
                        features = features.reshape((64,))
                        cols = pl.ds(start, 64)
                        for group in range(0, _LANES, 4):
                            lanes = range(group, group + 4)
                            terms = [
                                _unpack(gathered[r, cols], shifts[r], masks[r]) * w[r]
                                for r in lanes
                            ]
                            for r, term in zip(lanes, terms):
                                dest = jnp.full_like(features, dst[r])
                                plsc.addupdate_scatter(acc, (dest, features), term)

                    plsc.parallel_loop(0, width, step=64)(columns)

                accumulate(source)

            # A push stream frees its VMEM tile before the HBM write
            # completes. Wait for that read before reusing each buffer.
            copies = []
            for tile in range(_BLOCK // 16):
                buf = tile % 2
                if tile >= 2:
                    copies[tile - 2].wait_read()

                def pack(start, tile=tile, buf=buf):
                    cols = pl.ds(start, 64)
                    rows = acc[pl.ds(tile * 16, 16), cols].astype(jnp.bfloat16)
                    tiles[buf, :, cols] = pltpu.bitcast(rows, jnp.uint32)

                plsc.parallel_loop(0, width, step=64)(pack)
                dest = pl.multiple_of(block_id * (_BLOCK // 2) + tile * 8, 8)
                copies.append(pltpu.async_copy(
                    tiles.at[buf],
                    result.at[pl.ds(dest, 8), pl.ds(col * width, width)],
                    src_sem=out_sem.at[buf],
                ))
            for copy in copies[-2:]:
                copy.wait_read()

            @pl.when(step.index[0] == blocks - 1)
            def finish_writes():
                # One write fence drains all outstanding pushes to HBM.
                copies[-1].wait_write()

        block(meta_hbm, weights_hbm, counts_hbm, scratches=(sem,))

    return kernel(x, meta, weights, counts)


def _cpu(x, meta, weights, counts, n, k):
    # SparseCore vector primitives have no CPU interpreter. Exercise the
    # same packed metadata, BF16 half selection and reduction on CPU.
    words = pltpu.bitcast(x, jnp.int32)
    shift, keep = _decode(meta)
    rows = _unpack(words[meta & _PAIR_INDEX], shift[:, None], keep[:, None])
    terms = rows * weights[:, None]
    if counts is None:
        return terms.reshape(n, 2, -1).sum(axis=1).astype(x.dtype)
    dest = (meta >> 24) & (_BLOCK - 1)
    dest += (jnp.arange(meta.size) // (_BLOCK * k)) * _BLOCK
    acc = jnp.zeros((n, x.shape[1]), jnp.float32)
    return acc.at[dest].add(terms).astype(x.dtype)


def run(x, indices, topk_weights, valid_rows_mask):
    tokens, k = indices.shape
    rows, hidden = x.shape
    mesh = None
    if jax.default_backend() == "tpu":
        mesh = plsc.VectorSubcoreMesh(core_axis_name="core", subcore_axis_name="subcore")
    # For the benchmark widths, this gives aligned tiles up to 1024 columns.
    parts = 1
    while hidden // parts > 1024:
        parts *= 2
    alignment = (16 if k == 2 else _BLOCK) * (mesh.size // parts if mesh else 1)
    n = pl.cdiv(tokens, alignment) * alignment
    if n != tokens:
        padding = ((0, n - tokens), (0, 0))
        indices = jnp.pad(indices, padding)
        topk_weights = jnp.pad(topk_weights, padding)
        valid_rows_mask = jnp.pad(valid_rows_mask, padding)
    padded_rows = max(16, rows + rows % 2)
    if padded_rows != rows:
        x = jnp.pad(x, ((0, padded_rows - rows), (0, 0)))

    meta, weights, counts = _metadata(indices, topk_weights, valid_rows_mask)
    if mesh is None:
        out = _cpu(x, meta, weights, counts, n, k)
    elif k == 2:
        out = _two_routes(x, meta, weights, mesh, parts, n)
    else:
        out = _ragged(x, meta, weights, counts, mesh, parts, n, k)
    return out[:tokens]

# Portions adapted from Tokamax 0.0.18, csa_gather and sparse_mla.
# Copyright 2026 Google LLC. All Rights Reserved.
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
"""Sparse MLA with block-parallel compressed gather and single-pass softmax."""

import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc
import jax.numpy as jnp


def _interpret():
    return False if jax.default_backend() == "tpu" else pltpu.InterpretParams()


def _translate(cu, pages, topk):
    # Each 128-lane vreg row holds the complete page tables of two
    # sequences. Select a row and a half-row offset using the query bounds.
    nseq = cu.shape[0] - 1
    tokens, k = topk.shape
    assert pages.size == 64 * nseq and nseq % 2 == 0
    # Power-of-two prefix of the physical cache for masked reads.
    dummy_mask = (1 << ((pages.size * 16).bit_length() - 1)) - 1

    def kernel(bounds, pairs, indices, out):
        win_shape = (tokens, 128)
        rows = lax.broadcasted_iota(jnp.int32, win_shape, 0)
        window = jnp.broadcast_to(pairs[0:1, :], win_shape)
        base = jnp.zeros(win_shape, jnp.int32)
        for s in range(1, nseq):
            after = rows >= bounds[s]
            if s % 2 == 0:
                window = jnp.where(after, pairs[s // 2:s // 2 + 1, :], window)
            base = jnp.where(after, (s % 2) * 64, base)

        pos = indices[...]
        col = ((pos >> 4) & 63) + jnp.tile(base, (1, k // 128))
        page = jnp.take_along_axis(window, col, axis=1, mode="promise_in_bounds")
        physical = (page << 4) + (pos & 15)
        # Spread dummy reads across the cache, even for an empty query.
        slot = lax.broadcasted_iota(jnp.int32, pos.shape, 1)
        token = lax.broadcasted_iota(jnp.int32, pos.shape, 0)
        out[...] = jnp.where(pos >= 0, physical, (slot + token * (k + 9)) & dummy_mask)

    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct(topk.shape, jnp.int32),
        grid_spec=pltpu.PrefetchScalarGridSpec(num_scalar_prefetch=1, grid=(1,)),
        compiler_params=pltpu.CompilerParams(disable_bounds_checks=True),
        interpret=_interpret(),
        name="mla_page_lookup",
    )(cu, pages.reshape(-1, 128), topk)


def _gather(nope, rope, indices, chunk):
    # Four outstanding 16-row gathers per cache. Split decode queries
    # across two subcores. For the mixed batch keep the same pipeline
    # running across two queries, amortizing the initial read latency.
    tokens, k = indices.shape
    steps = chunk // 64
    groups = indices.size // chunk
    assert k == 512 and indices.size % chunk == 0 and groups <= 32

    def kernel(src_n, src_r, ids, dst_n, dst_r, id_block):
        group = lax.axis_index(("cores", "subs"))

        @pl.when(group < groups)
        def gather_group():
            pltpu.sync_copy(ids.at[pl.ds(group * chunk, chunk)], id_block)

            def spec(s, cols):
                return pl.BlockSpec(
                    (pl.Indirect(16), cols),
                    lambda r: (id_block[pl.ds(64 * r + 16 * s, 16)], 0),
                )

            def rope_offset(r):
                # The two halves of a query occupy disjoint lane ranges.
                i = group * steps + r
                return (i // 8) * 4 + i % 4, (i // 4) % 2

            def write(inner, *blocks):
                start = group * chunk + inner.index[0] * 64
                copies = [
                    pltpu.async_copy(
                        blocks[s], dst_n.at[pl.ds(start + 16 * s, 16)]
                    ) for s in range(4)
                ]
                # A free TC bitcast will turn successive halves of each
                # int32 into the corresponding channels of adjacent tokens.
                for s in range(4):
                    part = blocks[s + 4]
                    for i in range(8):
                        lo = part[pl.ds(2 * i, 1), :]
                        hi = part[pl.ds(2 * i + 1, 1), :]
                        row = pl.ds(s * 8 + i, 1)
                        blocks[8][row, :32] = (lo & 65535) | (hi << 16)
                        blocks[8][row, 32:] = lax.shift_right_logical(lo, 16) | (hi & -65536)
                for cp in copies:
                    cp.wait()

            pltpu.emit_pipeline(
                write, grid=(steps,),
                in_specs=tuple(spec(s, cols) for cols in (128, 32) for s in range(4)),
                out_specs=(pl.BlockSpec((32, 64), rope_offset),),
                # The pipeline fences HBM writes on exit. Only the
                # source read must complete before a slot is reused.
                output_wait_read_only=True,
                _explicit_indices=True,
            )(*([src_n] * 4), *([src_r] * 4), dst_r)

    mesh = plsc.VectorSubcoreMesh(core_axis_name="cores", subcore_axis_name="subs")
    packed, rotary = pl.kernel(
        kernel, mesh=mesh, name="mla_sc_gather", interpret=_interpret(),
        out_type=(
            jax.ShapeDtypeStruct((tokens * k, 128), jnp.int32),
            jax.ShapeDtypeStruct((tokens * k // 4, 128), jnp.int32),
        ),
        scratch_types=(pltpu.VMEM((chunk,), jnp.int32),),
        compiler_params=pltpu.CompilerParams(
            use_tc_tiling_on_sc=False, needs_layout_passes=True, disable_bounds_checks=True,
        ),
    )(nope.reshape(-1, 128), rope.reshape(-1, 32), indices.reshape(-1))
    return packed.reshape(tokens, k, 128), rotary.reshape(tokens, k // 4, 128)


def _unpack(words, rotary):
    # Extract the four byte planes independently. Their lane order is
    # already that of Q, so the only shuffle needed is within 128 lanes.
    planes = [lax.shift_right_logical(words, 8 * i).astype(jnp.uint8) for i in range(4)]
    scale = pltpu.bitcast(planes[3], jnp.float8_e8m0fnu).astype(jnp.bfloat16)
    first = lax.broadcasted_iota(jnp.int32, words.shape, 1) < 64
    scale = jnp.where(first, pltpu.roll(scale, 64, 1), scale)
    blocks = [
        pltpu.bitcast(x, jnp.float8_e4m3fn).astype(jnp.bfloat16) * scale
        for x in planes
    ]
    r = pltpu.bitcast(rotary, jnp.bfloat16)
    r = jnp.concatenate((pltpu.roll(r, 64, 1), r), axis=0)
    blocks[3] = jnp.where(first, blocks[3], r)
    return jnp.concatenate(blocks, axis=1)


def _attention(q, packed, rotary, positions, sinks, accum, swa_l, swa_m):
    # Pipeline QK/softmax for the next token with the preceding PV.
    # Six queries fit both timed shapes without a tail program.
    tokens = q.shape[0]
    batch = 6 if tokens % 6 == 0 else 1

    def kernel(qr, nr, rr, ar, pr, sr, lr, mr, out):
        start = pl.program_id(0) * batch
        sink = sr[...][:, None]

        def finish(i, kv, p, alpha, denom):
            pv = jnp.dot(p, kv, preferred_element_type=jnp.float32)
            numerator = pv + ar[i].astype(jnp.float32) * alpha
            out[i] = (numerator * pltpu.reciprocal(denom, approx=True)).astype(q.dtype)

        pending = None
        for i in range(batch):
            kv = _unpack(nr[i], rr[i])
            score = jnp.dot(qr[i], kv.T, preferred_element_type=jnp.float32)
            score = jnp.where(pr[start + i, :][None, :] >= 0, score, -jnp.inf)
            prev_m = mr[start + i, :][:, None]
            high = jnp.maximum(prev_m, jnp.max(score, axis=1, keepdims=True))
            p = jnp.exp(score - high)
            alpha = jnp.exp(prev_m - high)
            denom = (jnp.sum(p, axis=1, keepdims=True)
                     + lr[start + i, :][:, None] * alpha + jnp.exp(sink - high))
            if pending is not None:
                finish(*pending)
            pending = (i, kv, p.astype(jnp.bfloat16), alpha, denom)
        finish(*pending)

    def tiled(x):
        return pl.BlockSpec((batch, *x.shape[1:]), lambda b: (b, 0, 0))

    return pl.pallas_call(
        kernel,
        grid=(tokens // batch,),
        out_shape=jax.ShapeDtypeStruct(q.shape, q.dtype),
        in_specs=[tiled(x) for x in (q, packed, rotary, accum)] + [pl.BlockSpec()] * 4,
        out_specs=tiled(q),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",), disable_bounds_checks=True,
        ),
        interpret=_interpret(),
        name="mla_attention",
    )(q, packed, rotary, accum, positions, sinks, swa_l, swa_m)


def run(q, cache_kv_nope, cache_kv_rope, topk_indices, page_indices,
        cu_q_lens, distribution, attention_sinks, swa_accumulation, swa_l, swa_m):
    # All queries in these buckets are active. The cumulative lengths
    # specify their owners regardless of the decode/prefill grouping.
    del distribution
    t, k = topk_indices.shape
    nseq = cu_q_lens.size - 1
    chunk = 256 if t <= 16 else 1024
    if (k == 512 and page_indices.size == nseq * 64 and nseq % 2 == 0
            and t * k % chunk == 0 and t * k <= chunk * 32):
        idx = _translate(cu_q_lens, page_indices, topk_indices)
        packed, rotary = _gather(cache_kv_nope, cache_kv_rope, idx, chunk)
    else:
        # For small tables gather only the selected rows with XLA.
        seq = jnp.sum(jnp.arange(t)[:, None] >= cu_q_lens[1:], axis=1)
        pos = jnp.maximum(topk_indices, 0)
        table = page_indices.reshape(nseq, -1)
        pages = table[seq[:, None], pos >> 4]
        packed = cache_kv_nope[pages, pos & 15]
        r = cache_kv_rope.reshape(-1, 16, 32)[pages, pos & 15]
        even, odd = r[:, ::2], r[:, 1::2]
        low = (even & 65535) | (odd << 16)
        high = lax.shift_right_logical(even, 16) | (odd & -65536)
        pairs = jnp.concatenate((low, high), axis=-1)
        rotary = jnp.concatenate((pairs[:, :k // 4], pairs[:, k // 4:]), axis=-1)

    return _attention(q, packed, rotary, topk_indices, attention_sinks,
                      swa_accumulation, swa_l, swa_m)

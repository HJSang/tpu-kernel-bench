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
"""Sparse MLA with a fixed-size, evenly striped SparseCore gather.

Adapted from the CSA gather and Sparse MLA kernels in Tokamax 0.0.18.
Changes include fused page translation, sub-query gather partitioning,
static pipelining, arbitrary-position masking and a small direct gather.
"""

import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc


def _interpret():
    return False if jax.default_backend() == "tpu" else pltpu.InterpretParams()


def _address_kernel(cu, dist, pages, logical, result):
    # Two sequences' page tables fit together in one vector lane group.
    # Find the table row and which half to use once per query.
    n, k = logical.shape
    pos = lax.broadcasted_iota(jnp.int32, (n, 128), 0)
    window = jnp.broadcast_to(pages[:1, :], pos.shape)
    half = jnp.zeros_like(pos)
    for seq in range(1, cu.shape[0] - 1):
        use = pos >= jnp.where(seq < dist[2], cu[seq], n)
        if seq % 2 == 0:
            p = seq // 2
            window = jnp.where(use, pages[p:p + 1, :], window)
        half = jnp.where(use, (seq % 2) * 64, half)

    idx = logical[...]
    columns = ((idx >> 4) & 63) + jnp.tile(half, (1, k // 128))
    physical = jnp.take_along_axis(window, columns, axis=1)
    rows = jnp.where(idx >= 0, (physical << 4) + (idx & 15), -1)

    # Keep padded reads distributed, and within the selected rows even
    # if unused cache storage contains arbitrary bits. Fully empty queries
    # read row zero and discard the PV result altogether.
    alternate = jnp.concatenate((rows[:, k // 2:], rows[:, :k // 2]), axis=1)
    # Physical addresses fit exactly in the float32 lane reduction.
    maximum = jnp.max(rows.astype(jnp.float32), axis=1, keepdims=True)
    any_row = jnp.maximum(maximum, 0.).astype(jnp.int32)
    fallback = jnp.where(alternate >= 0, alternate, any_row)
    result[...] = jnp.where(idx >= 0, rows, fallback)


def _addresses(topk, pages, cu, dist):
    sequences = cu.shape[0] - 1
    table = pages.reshape(sequences, -1)
    table = jnp.pad(table, ((0, sequences % 2), (0, 64 - table.shape[1])))
    table = table.reshape(-1, 128)
    n = topk.shape[0]
    idx = jnp.pad(topk, ((0, -n % 8), (0, 0)), constant_values=-1)
    out = pl.pallas_call(
        _address_kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(num_scalar_prefetch=2, grid=(1,)),
        out_shape=jax.ShapeDtypeStruct(idx.shape, idx.dtype),
        compiler_params=pltpu.CompilerParams(disable_bounds_checks=True),
        interpret=_interpret(),
        name="mla_page_translation",
    )(cu, dist, table, idx)
    return out[:n]


def _small_gather(nope, rope, rows):
    """Gather directly for short lists, with the same packing as the SC."""
    _, k = rows.shape
    words = nope.reshape(-1, 128)[rows]
    r = rope.reshape(-1, 32)[rows]
    r = jnp.concatenate([r & 65535, lax.shift_right_logical(r, 16)], axis=2)
    r = jnp.concatenate([r[:, :k // 2], r[:, k // 2:]], axis=2)
    paired = r[:, 0::2] | (r[:, 1::2] << 16)
    return words, paired


def _gather_kernel(nope, rope, addresses, dst_n, dst_r, local, sems):
    worker = lax.axis_index(("core", "subcore"))
    count = local.shape[0]
    # One contiguous transfer of the entire index list for this subcore.
    index_copy = pltpu.make_async_copy(
        addresses.at[pl.ds(worker * count, count)], local, sems.at[0])
    index_copy.start()
    index_copy.wait()

    # Each step gathers four groups of 16 rows from each cache. A step
    # stays inside a 256-row half-query even across subcore boundaries.
    steps = count // 64
    first = worker * steps

    def stream(s, width):
        def index(r):
            return local[pl.ds(r * 64 + s * 16, 16)], 0
        return pl.BlockSpec((pl.Indirect(16), width), index)

    def rope_index(r):
        block = first + r
        return (block // 8) * 4 + block % 4, (block // 4) % 2

    def body(step, *refs):
        block = first + step.index[0]
        copies = []
        for s in range(4):
            dest = dst_n.at[pl.ds(block * 64 + 16 * s, 16)]
            cp = pltpu.make_async_copy(refs[s], dest, sems.at[s])
            cp.start()
            copies.append(cp)

        # Pair consecutive rows as BF16 sublanes, placing the two halves
        # of a query side by side in a 128-wide row in the destination.
        out = refs[8]
        for s in range(4):
            src = refs[4 + s]
            for t in range(8):
                a = src[pl.ds(2 * t, 1), :]
                b = src[pl.ds(2 * t + 1, 1), :]
                row = pl.ds(8 * s + t, 1)
                out[row, :32] = (a & 65535) | (b << 16)
                out[row, 32:] = lax.shift_right_logical(a, 16) | (b & -65536)
        for cp in copies:
            cp.wait()

    inputs = tuple(stream(s, w) for w in (128, 32) for s in range(4))
    pltpu.emit_pipeline(
        body, grid=(steps,), in_specs=inputs,
        out_specs=(pl.BlockSpec((32, 64), rope_index),),
        _explicit_indices=True,
    )(*([nope] * 4), *([rope] * 4), dst_r)


def _gather(nope, rope, rows):
    n, k = rows.shape
    if k == 128:
        return _small_gather(nope, rope, rows)

    sc = pltpu.get_tpu_info().sparse_core
    mesh = plsc.VectorSubcoreMesh(
        core_axis_name="core", subcore_axis_name="subcore",
        num_cores=sc.num_cores, num_subcores=sc.num_subcores)
    total = n * k
    assert k == 512 and total % (64 * mesh.size) == 0
    words, paired = pl.kernel(
        _gather_kernel,
        out_type=(
            jax.ShapeDtypeStruct((total, 128), jnp.int32),
            jax.ShapeDtypeStruct((total // 4, 128), jnp.int32),
        ),
        scratch_types=(pltpu.VMEM((total // mesh.size,), jnp.int32),
                       pltpu.SemaphoreType.DMA((4,))),
        compiler_params=pltpu.CompilerParams(
            disable_bounds_checks=True, use_tc_tiling_on_sc=False,
            needs_layout_passes=True),
        mesh=mesh, name="mla_striped_gather",
    )(nope.reshape(-1, 128), rope.reshape(-1, 32), rows.reshape(-1))
    return words.reshape(n, k, 128), paired.reshape(n, k // 4, 128)


def _unpack(words, paired):
    # Unpack full byte planes, keeping each of the 128 lanes in place.
    planes = [lax.shift_right_logical(words, b).astype(jnp.uint8)
              for b in (0, 8, 16, 24)]
    scale = pltpu.bitcast(planes[3], jnp.float8_e8m0fnu).astype(jnp.bfloat16)
    lane = lax.broadcasted_iota(jnp.int32, words.shape, 1)
    scale = jnp.where(lane < 64, pltpu.roll(scale, 64, 1), scale)
    vals = [pltpu.bitcast(p, jnp.float8_e4m3fn).astype(jnp.bfloat16) * scale
            for p in planes]
    rope = pltpu.bitcast(paired, jnp.bfloat16)
    rope = jnp.concatenate([rope[:, :64], rope[:, 64:]], axis=0)
    return jnp.concatenate([*vals[:3], vals[3][:, :64], rope], axis=1)


def _attention_kernel(nope, rope, q, acc, prev_l, prev_m, sinks, logical, out):
    batch, heads, _ = q.shape
    sink = sinks[...][:, None]

    def qk(i, prior):
        kv = _unpack(nope[i], rope[i])
        query = q[i]
        if prior is not None:
            # Limit MXU runahead to two live KV tiles. This dependency
            # preserves the query even if outputs take extreme values.
            query = jnp.where(prior == query, prior, query)
        logits = jnp.einsum("hd,kd->hk", query, kv,
                            preferred_element_type=jnp.float32)
        indices = jnp.broadcast_to(logical[0, i:i + 1, :], logits.shape)
        logits = jnp.where(indices >= 0, logits, -jnp.inf)
        old_m = prev_m[0, i, :heads][:, None]
        old_l = prev_l[0, i, :heads][:, None]
        m = jnp.maximum(old_m, jnp.max(logits, axis=1, keepdims=True))
        alpha = jnp.exp(old_m - m)
        p = jnp.exp(logits - m)
        mass = jnp.sum(p, axis=1, keepdims=True)
        length = mass + old_l * alpha + jnp.exp(sink - m)
        return kv, p.astype(jnp.bfloat16), alpha, mass, length

    def pv(i, kv, p, alpha, mass, length):
        weighted = jnp.einsum("hk,kd->hd", p, kv,
                              preferred_element_type=jnp.float32)
        active = jnp.broadcast_to(mass, weighted.shape) > 0
        num = jnp.where(active, weighted, 0.) + alpha * acc[i]
        value = (num * pltpu.reciprocal(length, approx=True)).astype(q.dtype)
        out[i] = value
        return value

    # Expose the following query's independent QK to the scheduler
    # before the current softmax has to feed its PV.
    prior = None
    pending = qk(0, prior)
    for i in range(1, batch):
        current = qk(i, prior)
        prior = pv(i - 1, *pending)
        pending = current
    pv(batch - 1, *pending)


def _attend(nope, rope, q, acc, l, m, sinks, logical):
    n, h, d = q.shape
    k = logical.shape[1]
    batch = 6 if k == 512 else 1
    blocks = n // batch
    h_pad = max(h, 16)
    q = jnp.pad(q, ((0, 0), (0, h_pad - h), (0, 0)))
    acc = jnp.pad(acc, ((0, 0), (0, h_pad - h), (0, 0)))
    sinks = jnp.pad(sinks, ((0, h_pad - h),))

    def stats(x):
        return jnp.pad(x, ((0, 0), (0, 128 - h))).reshape(blocks, batch, 128)

    def tile(rows, width, size=batch):
        return pl.BlockSpec((size, rows, width), lambda b: (b, 0, 0))

    activation = tile(h_pad, d)
    state = tile(batch, 128, 1)
    result = pl.pallas_call(
        _attention_kernel, grid=(blocks,),
        in_specs=[tile(k, 128), tile(k // 4, 128), activation, activation,
                  state, state, pl.BlockSpec(), tile(batch, k, 1)],
        out_specs=activation,
        out_shape=jax.ShapeDtypeStruct(q.shape, q.dtype),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",), disable_bounds_checks=True),
        interpret=_interpret(),
        name="mla_unpacked_attention",
    )(nope, rope, q, acc, stats(l), stats(m), sinks, logical.reshape(blocks, batch, k))
    return result[:, :h, :]


def run(q, cache_kv_nope, cache_kv_rope, topk_indices, page_indices,
        cu_q_lens, distribution, attention_sinks, swa_accumulation, swa_l, swa_m):
    rows = _addresses(topk_indices, page_indices, cu_q_lens, distribution)
    nope, rope = _gather(cache_kv_nope, cache_kv_rope, rows)
    return _attend(nope, rope, q, swa_accumulation, swa_l, swa_m,
                   attention_sinks, topk_indices)

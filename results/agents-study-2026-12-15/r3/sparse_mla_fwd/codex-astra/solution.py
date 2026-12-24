"""Sparse MLA on TPU7x.

The packed gather layout and plane-wise dequantization are adapted from
Tokamax 0.0.18, csa_gather and sparse_mla (Copyright 2026 Google LLC,
Apache License 2.0, https://www.apache.org/licenses/LICENSE-2.0).
"""

import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc


def _interleave_rope(rows, result, base):
    # Merge a pair of tokens into the low and high BF16 halves of a
    # word. The source instead packs channels d and d+32 together.
    for i in range(8):
        for j in (0, 16):
            slab = pl.ds(j, 16)
            a = rows[2 * i, slab]
            b = rows[2 * i + 1, slab]
            result[base + i, slab] = (a & 65535) | (b << 16)
            result[base + i, pl.ds(j + 32, 16)] = lax.shift_right_logical(a, 16) | (b & -65536)


def _gather(nope, rope, logical, table, ends, out_nope, out_rope,
            local_idx, local_table, local_ends, physical, sems):
    """Each subcore handles a contiguous stripe of the flattened requests."""
    worker = lax.axis_index(('core', 'lane_group'))
    count = physical.shape[0]
    start = worker * count

    # Include up to half a query of lookback, allowing padding slots to
    # reuse earlier valid positions instead of reading arbitrary cache bytes.
    prefix = jnp.minimum(start, 256)
    transfers = (
        pltpu.make_async_copy(logical.at[pl.ds(start - prefix, count + 256)], local_idx, sems.at[0]),
        pltpu.make_async_copy(table, local_table, sems.at[1]),
        pltpu.make_async_copy(ends, local_ends, sems.at[2]),
    )
    for transfer in transfers:
        transfer.start()
    for transfer in transfers:
        transfer.wait()

    # A stripe may cross sequence boundaries. A group of 64 cannot
    # cross a token boundary because there are 512 slots per token.
    boundaries = local_ends[...]

    @plsc.parallel_loop(0, count, step=64)
    def translate(offset):
        token = (start + offset) >> 9
        seq = plsc.all_reduce_population_count(boundaries <= token)
        for stream in range(4):
            pos = offset + 16 * stream
            sl = pl.ds(pos, 16)
            indices = local_idx[pl.ds(prefix + pos, 16)]
            alt = local_idx[pl.ds(prefix + pos - ((start + offset) & 256), 16)]
            # A dummy read can use token zero if both positions are
            # padded. Only the original indices determine the score mask.
            idx = jnp.where(indices < 0, jnp.maximum(alt, 0), indices)
            page = plsc.load_gather(local_table, ((seq << 6) + (idx >> 4),))
            physical[sl] = (page << 4) + (idx & 15)

    def read_spec(stream, width):
        def index(step):
            return physical[pl.ds(step * 64 + stream * 16, 16)], 0
        return pl.BlockSpec((pl.Indirect(16), width), index)

    # Each step fills one half of 32 words x 128 lanes. Pairing the
    # two 256-entry halves of each query keeps all HBM rows full.
    def rope_position(step):
        group = worker * (count // 64) + step
        return (group >> 3) * 4 + (group & 3), (group >> 2) & 1

    def step_body(step, *bufs):
        first = start + 64 * step.index[0]
        copies = []
        for s in range(4):
            dst = out_nope.at[pl.ds(first + 16 * s, 16)]
            copy = pltpu.make_async_copy(bufs[s], dst, sems.at[s])
            copy.start()
            copies.append(copy)
        for s in range(4):
            _interleave_rope(bufs[4 + s], bufs[8], s * 8)
        for copy in copies:
            copy.wait()

    pltpu.emit_pipeline(
        step_body,
        grid=(count // 64,),
        in_specs=tuple(read_spec(s, width) for width in (128, 32) for s in range(4)),
        out_specs=(pl.BlockSpec((32, 64), rope_position),),
        _explicit_indices=True,
    )(*([nope] * 4), *([rope] * 4), out_rope)


def _sparse_gather(nope, rope, topk, table, cu, distribution):
    mesh = plsc.VectorSubcoreMesh(core_axis_name='core', subcore_axis_name='lane_group')
    total = topk.size
    count = total // mesh.size
    assert count % 64 == 0 and count * mesh.size == total
    # Keep one SIMD vector of sequence ends on each subcore.
    ends = jnp.pad(cu[1:], (0, 17 - cu.size))
    ends = jnp.where(jnp.arange(16) < distribution[2], ends, topk.shape[0])

    gathered, paired = pl.kernel(
        _gather,
        out_type=(jax.ShapeDtypeStruct((total, 128), jnp.int32),
                  jax.ShapeDtypeStruct((total // 4, 128), jnp.int32)),
        scratch_types=(
            pltpu.VMEM((count + 256,), jnp.int32),
            pltpu.VMEM(table.shape, jnp.int32),
            pltpu.VMEM((16,), jnp.int32),
            pltpu.VMEM((count,), jnp.int32),
            pltpu.SemaphoreType.DMA((4,)),
        ),
        compiler_params=pltpu.CompilerParams(
            use_tc_tiling_on_sc=False, needs_layout_passes=False, disable_bounds_checks=True),
        mesh=mesh,
        name='paged_mla_gather',
    )(nope.reshape(-1, 128), rope.reshape(-1, 32), topk.reshape(-1), table, ends)
    return gathered.reshape(-1, 512, 128), paired.reshape(-1, 128, 128)


def _small_gather(nope, rope, topk, table, cu, distribution):
    """Gather into the same two buffers for small, irregular shapes."""
    t, k = topk.shape
    n = cu.size - 1
    ends = jnp.where(jnp.arange(n) < distribution[2], cu[1:], t)
    seq = jnp.sum(jnp.arange(t)[:, None] >= ends, axis=1)
    position = jnp.maximum(topk, 0)
    page = table.reshape(n, -1)[seq[:, None], position >> 4]
    rows = page * 16 + (position & 15)
    a = nope.reshape(-1, 128)[rows]
    r = rope.reshape(-1, 32)[rows].reshape(t, 2, k // 4, 2, 32)
    lo, hi = r[..., 0, :], r[..., 1, :]
    b = jnp.concatenate(((lo & 65535) | (hi << 16),
                         lax.shift_right_logical(lo, 16) | (hi & -65536)), axis=-1)
    return a, b.transpose(0, 2, 1, 3).reshape(t, k // 4, 128)


def _decode(words, rope):
    # Byte b in lane j encodes feature 128*b + j. Scales are in the
    # upper half of plane 3 and repeat with period 64.
    planes = [lax.shift_right_logical(words, 8 * b).astype(jnp.uint8)
              for b in range(4)]
    scale = pltpu.bitcast(planes[3], jnp.float8_e8m0fnu).astype(jnp.bfloat16)
    left = lax.broadcasted_iota(jnp.int32, words.shape, 1) < 64
    scale = jnp.where(left, pltpu.roll(scale, 64, 1), scale)
    parts = [pltpu.bitcast(x, jnp.float8_e4m3fn).astype(jnp.bfloat16) * scale
             for x in planes]
    tail = jnp.concatenate((rope[:, :64], rope[:, 64:]), axis=0)
    return jnp.concatenate((*parts[:3], parts[3][:, :64], tail), axis=1)


def _attend(q, nope, rope, idx, sinks, swa, ls, ms, out):
    batch, heads, _ = q.shape
    sink = sinks[...][:, None]

    def finish(i, kv, p, alpha, denom):
        pv = jnp.dot(p.astype(jnp.bfloat16), kv, preferred_element_type=jnp.float32)
        num = pv + alpha * swa[i, :, :].astype(jnp.float32)
        out[i, :, :] = (num * pltpu.reciprocal(denom, approx=True)).astype(q.dtype)

    # Leave independent work between the two matmuls on the same KV.
    previous = None
    for i in range(batch):
        kv = _decode(nope[i, :, :], pltpu.bitcast(rope[i, :, :], jnp.bfloat16))
        s = jnp.dot(q[i, :, :], kv.T, preferred_element_type=jnp.float32)
        s = jnp.where(idx[i, :, :] >= 0, s, -jnp.inf)
        old = ms[i, 0, :heads][:, None]
        m = jnp.maximum(old, jnp.max(s, axis=1, keepdims=True))
        p = jnp.exp(s - m)
        alpha = jnp.exp(old - m)
        denom = (jnp.sum(p, axis=1, keepdims=True) +
                 alpha * ls[i, 0, :heads][:, None] + jnp.exp(sink - m))
        if previous is not None:
            finish(i - 1, *previous)
        previous = kv, p, alpha, denom
    finish(batch - 1, *previous)


def _attention(q, nope, rope, idx, sinks, swa, ls, ms, batch):
    t, h, d = q.shape
    k = idx.shape[1]

    def spec(m, n):
        return pl.BlockSpec((batch, m, n), lambda i: (i, 0, 0))

    args = {} if jax.default_backend() == 'tpu' else dict(interpret=pltpu.InterpretParams())
    return pl.pallas_call(
        _attend,
        out_shape=jax.ShapeDtypeStruct(q.shape, q.dtype),
        grid=(t // batch,),
        in_specs=(spec(h, d), spec(k, 128), spec(k // 4, 128),
                  spec(1, k), pl.BlockSpec(), spec(h, d), spec(1, h), spec(1, h)),
        out_specs=spec(h, d),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=('parallel',), disable_bounds_checks=True),
        name='mla_attention',
        **args,
    )(q, nope, rope, idx[:, None, :], sinks, swa, ls[:, None, :], ms[:, None, :])


def run(q, cache_kv_nope, cache_kv_rope, topk_indices, page_indices,
        cu_q_lens, distribution, attention_sinks, swa_accumulation, swa_l, swa_m):
    t, k = topk_indices.shape
    n = cu_q_lens.size - 1
    if k == 512 and t % 12 == 0 and n <= 16 and page_indices.size == n * 64:
        gather = _sparse_gather
        batch = 6
    else:
        gather = _small_gather
        batch = 2 if t % 2 == 0 else 1
    a, b = gather(cache_kv_nope, cache_kv_rope, topk_indices, page_indices,
                  cu_q_lens, distribution)
    return _attention(q, a, b, topk_indices, attention_sinks, swa_accumulation,
                      swa_l, swa_m, batch)

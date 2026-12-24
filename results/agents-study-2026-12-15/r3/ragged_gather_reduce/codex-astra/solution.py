"""Destination-major MoE combine on TPU7x SparseCore vector subcores."""

import functools

import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as sc
import jax.numpy as jnp


LANES = 16
BLOCK = 64
INDEX_BITS = 20
INDEX_MASK = (1 << INDEX_BITS) - 1
# A masked metadata word has its sign bit set and still addresses row zero.
MASKED = -(1 << 31)


def _pack(a, b):
    pair = sc.pack(a, b, format=sc.PackFormat.INTERLEAVED)
    return sc.bitcast(pair, jnp.uint32)


def _shifts(ids):
    # In the int32 view of x, row 2i occupies the low half of row i
    # and row 2i+1 the high half. A BF16 is the upper 16 bits of an FP32.
    return ((~ids) & 1) << 4


def _value(word, shift, keep):
    return lax.bitcast_convert_type((word << shift) & keep, jnp.float32)


def _pairs(x, idx, weights, y, ids, ws, sem, *, cols, parts, steps):
    """Produce sixteen tokens per step, without a VMEM accumulator."""
    worker = lax.axis_index(("core", "sub"))
    row, col = worker // parts, worker % parts

    # Fetch the entire route list for this subcore once.
    region = pl.ds(row * steps * 32, steps * 32)
    ci = pltpu.async_copy(idx.at[region], ids, sem)
    cw = pltpu.async_copy(weights.at[region], ws, sem)
    ci.wait()
    cw.wait()

    def gather(half):
        def at(i):
            ind = ids[pl.ds(i * 32 + half * 16, 16)]
            return (ind & INDEX_MASK) >> 1, col

        return pl.BlockSpec((pl.Indirect(16), cols), at)

    def step(pos, a, b, out):
        for half, data in enumerate((a, b)):
            routes = pl.ds(pos.index[0] * 32 + half * 16, 16)
            ind = ids[routes]
            scale = ws[routes]
            shifts = _shifts(ind)
            keep = jnp.where(ind < 0, 0, -65536)

            # Unroll eight routes across a full 128-column tile, reusing
            # the shifts, masks and weights over eight vector operations.
            for base in (0, 8):
                def combine(j):
                    def term(r, t):
                        sl = pl.ds(j + t * LANES, LANES)
                        v = _value(data[r, sl], shifts[r], keep[r])
                        return v * scale[r]

                    sums = [
                        [term(r, t) + term(r + 1, t) for t in range(8)]
                        for r in range(base, base + 8, 2)
                    ]
                    for p in range(2):
                        for t in range(8):
                            sl = pl.ds(j + t * LANES, LANES)
                            out[half * 4 + base // 4 + p, sl] = _pack(
                                sums[2 * p][t], sums[2 * p + 1][t]
                            )

                sc.parallel_loop(0, cols, step=128)(combine)

    x32 = x.bitcast(jnp.int32)
    pltpu.emit_pipeline(
        step,
        grid=(steps,),
        in_specs=(gather(0), gather(1)),
        out_specs=pl.BlockSpec((8, cols), lambda i: (row * steps + i, col)),
        output_wait_read_only=True,
        _explicit_indices=True,
    )(x32, x32, y.bitcast(jnp.uint32))


def _compact(ind, ws, compact, scales):
    """Stable compaction within one block. Both streams use the same cursor."""
    def compress(i, n):
        sl = pl.ds(i * LANES, LANES)
        ids = ind[sl]
        valid = ids >= 0
        dst = pl.ds(n, LANES)
        sc.store_compressed(compact.at[dst], ids, mask=valid)
        sc.store_compressed(scales.at[dst], ws[sl], mask=valid)
        return n + sc.all_reduce_population_count(valid)[0]

    count = sc.parallel_loop(
        0, ind.shape[0] // LANES, unroll=4, carry=jnp.int32(0)
    )(compress)

    # Fill any last partial vector with in-bounds indices and zero weights.
    dst = pl.ds(count, LANES)
    pad = jnp.arange(LANES) < ((-count) & (LANES - 1))
    sc.store_compressed(compact.at[dst], jnp.zeros(LANES, jnp.int32), mask=pad)
    sc.store_compressed(scales.at[dst], jnp.zeros(LANES, jnp.float32), mask=pad)
    return count


def _write_block(acc, tile, sem, y32, block_id, col, cols):
    """Pack adjacent tokens together and stream aligned tiles to HBM."""
    for pair in range(2):
        writes = []
        for buf in range(2):
            group = 2 * pair + buf

            def convert(j):
                rows = [
                    acc[pl.ds((group * LANES + r) * cols + j, LANES)]
                    for r in range(LANES)
                ]
                for p in range(8):
                    tile[buf, p, pl.ds(j, LANES)] = _pack(rows[2 * p], rows[2 * p + 1])

            sc.parallel_loop(0, cols, step=LANES)(convert)
            dst = y32.at[pl.ds(block_id * 32 + group * 8, 8), pl.ds(col * cols, cols)]
            writes.append(pltpu.async_copy(tile.at[buf], dst, src_sem=sem.at[buf]))
        for write in writes:
            write.wait_read()
    # A SparseCore push-stream write wait fences all outstanding writes.
    writes[-1].wait_write()


def _ragged(x, idx, weights, y, compact, scales, acc, tile, sem, *,
            cols, parts, steps, k):
    worker = lax.axis_index(("core", "sub"))
    row, col = worker // parts, worker % parts
    x32 = x.bitcast(jnp.int32)
    y32 = y.bitcast(jnp.uint32)

    def block(pos, ind, ws):
        def clear(j):
            acc[pl.ds(j, LANES)] = jnp.zeros(LANES, jnp.float32)

        sc.parallel_loop(0, BLOCK * cols, step=LANES, unroll=16)(clear)
        count = _compact(ind, ws, compact, scales)

        def at(i):
            ids = compact[pl.ds(i * LANES, LANES)]
            return (ids & INDEX_MASK) >> 1, col

        def reduce(group, data):
            start = group.index[0] * LANES
            sl = pl.ds(start, LANES)
            ids = compact[sl]
            scale = scales[sl]
            shifts = _shifts(ids)
            offsets = (ids >> INDEX_BITS) * cols
            keep = jnp.where(start + jnp.arange(LANES) < count, -65536, 0)

            # The accumulator is flat so a destination needs one base
            # address. Each add updates 16 consecutive FP32 values. Batch
            # loads before stores to expose independent work to the compiler.
            for base in range(0, LANES, 4):
                def update(j):
                    def term(r, t):
                        src = pl.ds(j + t * LANES, LANES)
                        v = _value(data[r, src], shifts[r], keep[r])
                        return v * scale[r]

                    batch = range(base, base + 4)
                    values = [[term(r, t) for t in range(8)] for r in batch]
                    for i, r in enumerate(batch):
                        for t in range(8):
                            dst = pl.ds(offsets[r] + j + t * LANES, LANES)
                            sc.addupdate(acc.at[dst], values[i][t])

                sc.parallel_loop(0, cols, step=128)(update)

        pltpu.emit_pipeline(
            reduce, grid=(pl.cdiv(count, LANES),),
            in_specs=pl.BlockSpec((pl.Indirect(LANES), cols), at),
            out_specs=(), _explicit_indices=True,
        )(x32)
        _write_block(acc, tile, sem, y32, row * steps + pos.index[0], col, cols)

    spec = pl.BlockSpec((BLOCK * k,), lambda i: (row * steps + i,))
    pltpu.emit_pipeline(
        block, grid=(steps,), in_specs=(spec, spec),
        out_specs=(), _explicit_indices=True,
    )(idx, weights)


def _cpu(x, ids, weights):
    # SparseCore intrinsics lack CPU interpret rules. Emulate the packed
    # gather and the same bit selection with ordinary JAX operations.
    bits = lax.bitcast_convert_type(x, jnp.uint16).astype(jnp.int32)
    packed = bits[::2] | (bits[1::2] << 16)
    words = packed[(ids & INDEX_MASK) >> 1]
    keep = jnp.where(ids < 0, 0, -65536)
    values = _value(words, _shifts(ids)[..., None], keep[..., None])
    return (values * weights[..., None]).sum(1, dtype=jnp.float32).astype(x.dtype)


def run(x, indices, topk_weights, valid_rows_mask):
    tokens, k = indices.shape
    rows, width = x.shape
    if rows % 2:
        x = jnp.pad(x, ((0, 1), (0, 0)))
    if k != 2:
        dest = (jnp.arange(tokens, dtype=jnp.int32) % BLOCK) << INDEX_BITS
        indices = indices | dest[:, None]
    ids = jnp.where(valid_rows_mask, indices, MASKED)
    scale = topk_weights.astype(jnp.float32)
    if jax.default_backend() != "tpu":
        return _cpu(x, ids, scale)

    mesh = sc.VectorSubcoreMesh(core_axis_name="core", subcore_axis_name="sub")
    # 1024 columns for widths 2048 and 4096, 896 for 7168. At most
    # 448 KiB per subcore for accumulator, output and gather buffers,
    # plus compact routes and double-buffered metadata (512 KiB limit).
    parts = 1
    while width // parts > 1024:
        parts *= 2
    cols = width // parts
    block = 16 if k == 2 else BLOCK
    alignment = mesh.size // parts * block
    steps = pl.cdiv(tokens, alignment)
    padded = steps * alignment
    if tokens < padded:
        pad = ((0, padded - tokens), (0, 0))
        ids = jnp.pad(ids, pad, constant_values=MASKED)
        scale = jnp.pad(scale, pad)

    if k == 2:
        fn = _pairs
        scratch = (
            pltpu.VMEM((32 * steps,), jnp.int32),
            pltpu.VMEM((32 * steps,), jnp.float32),
            pltpu.SemaphoreType.DMA,
        )
    else:
        fn = functools.partial(_ragged, k=k)
        scratch = (
            pltpu.VMEM((BLOCK * k + LANES,), jnp.int32),
            pltpu.VMEM((BLOCK * k + LANES,), jnp.float32),
            pltpu.VMEM((BLOCK * cols,), jnp.float32),
            pltpu.VMEM((2, 8, cols), jnp.uint32),
            pltpu.SemaphoreType.DMA((2,)),
        )

    out = pl.kernel(
        functools.partial(fn, cols=cols, parts=parts, steps=steps),
        mesh=mesh,
        out_type=jax.ShapeDtypeStruct((padded, width), x.dtype),
        scratch_types=scratch,
        compiler_params=pltpu.CompilerParams(
            use_tc_tiling_on_sc=True, needs_layout_passes=False,
            disable_bounds_checks=True,
        ),
        name="sc_combine",
    )(x, ids.reshape(-1), scale.reshape(-1))
    return out[:tokens]

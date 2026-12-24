import functools
import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp

EMPTY = -0x80000000


def _lanes():
    return lax.broadcasted_iota(jnp.int32, (8, 128), 1)


def _gather(x, idx):
    return jnp.take_along_axis(x, idx, axis=-1, mode="promise_in_bounds",
                               wrap_negative_indices=False)


def _better(oa, ia, ob, ib):
    return (oa > ob) | ((oa == ob) & (ia < ib))


def _stage(o, i, d, stage_log, descending):
    lanes = _lanes()
    partner = _gather(o, lax.bitwise_xor(lanes, d))
    partner_i = _gather(i, lax.bitwise_xor(lanes, d))
    upper = lax.bitwise_and(lanes, d) != 0
    if stage_log is None:
        want_max = ~upper if descending else upper
    else:
        parity = (lax.bitwise_and(lax.shift_right_arithmetic(lanes, stage_log), 1) == 0)
        direction = parity if descending else ~parity
        want_max = lax.bitwise_xor(direction, upper)
    swap = lax.bitwise_xor(~want_max, _better(partner, partner_i, o, i))
    return jnp.where(swap, partner, o), jnp.where(swap, partner_i, i)


def _sort(o, i, descending):
    for s in range(1, 8):
        stage_log = None if s == 7 else s
        for j in range(s - 1, -1, -1):
            o, i = _stage(o, i, 1 << j, stage_log, descending)
    return o, i


def _merge_desc(o, i):
    for j in range(6, -1, -1):
        o, i = _stage(o, i, 1 << j, None, True)
    return o, i


def _ord(x, valid):
    bits = lax.bitcast_convert_type(x.astype(jnp.float32), jnp.int32)
    sign = lax.shift_right_arithmetic(bits, 31)
    value = lax.bitwise_xor(bits, lax.bitwise_and(sign, 0x7fffffff))
    return jnp.where(valid, value, EMPTY)


def _topk_kernel(lengths, q, keys, scales, weights, out, top_o, top_i,
                 cand_o, cand_i, tau, group_count, page_count, token_count):
    g = pl.program_id(0)
    page = pl.program_id(1)

    @pl.when(page == 0)
    def _init():
        top_o[...] = jnp.full((8, 128), EMPTY, jnp.int32)
        cand_o[...] = jnp.full((8, 128), EMPTY, jnp.int32)
        top_i[...] = jnp.full((8, 128), -1, jnp.int32)
        cand_i[...] = jnp.full((8, 128), -1, jnp.int32)
        tau[...] = jnp.full((8, 128), EMPTY, jnp.int32)

    score_rows = []
    for b in range(8):
        def _score_one():
            dots = jnp.einsum("hd,kd->hk", q[b], keys[b].astype(q.dtype),
                              preferred_element_type=jnp.float32)
            score = (jnp.maximum(dots, 0.0) * weights[b][:, None]).sum(axis=0)
            return score * scales[b]
        if token_count % 8:
            score = lax.cond(g * 8 + b < token_count, _score_one,
                             lambda: jnp.zeros((128,), jnp.float32))
        else:
            score = _score_one()
        score_rows.append(score)
    scores = jnp.stack(score_rows, axis=0)
    idx = page * 128 + _lanes()
    length_vec = jnp.concatenate([
        jnp.full((1, 128), lengths[g * 8 + b], jnp.int32) for b in range(8)
    ], axis=0)
    valid = idx < length_vec
    tile_o = _ord(scores, valid)
    tile_i = idx
    old_tau = tau[...]
    hot = tile_o > old_tau
    collision = hot & (cand_o[...] > old_tau)

    @pl.when(jnp.any(hot))
    def _any_hot():
        @pl.when(~jnp.any(collision))
        def _stage_cold():
            cand_o[...] = jnp.where(hot, tile_o, cand_o[...])
            cand_i[...] = jnp.where(hot, tile_i, cand_i[...])

        @pl.when(jnp.any(collision))
        def _on_collision():
            shuffled_o = _gather(tile_o, lax.bitwise_xor(_lanes(), 64))
            shuffled_i = _gather(tile_i, lax.bitwise_xor(_lanes(), 64))
            shuffled_hot = shuffled_o > old_tau
            shuffled_collision = shuffled_hot & (cand_o[...] > old_tau)

            @pl.when(~jnp.any(shuffled_collision))
            def _secondary_stage():
                cand_o[...] = jnp.where(shuffled_hot, shuffled_o, cand_o[...])
                cand_i[...] = jnp.where(shuffled_hot, shuffled_i, cand_i[...])

            @pl.when(jnp.any(shuffled_collision))
            def _flush():
                asc_o, asc_i = _sort(cand_o[...], cand_i[...], False)
                take = _better(asc_o, asc_i, top_o[...], top_i[...])
                merged_o = jnp.where(take, asc_o, top_o[...])
                merged_i = jnp.where(take, asc_i, top_i[...])
                merged_o, merged_i = _merge_desc(merged_o, merged_i)
                top_o[...] = merged_o
                top_i[...] = merged_i
                kth = _gather(merged_o, jnp.full((8, 128), 15, jnp.int32))
                tau[...] = kth
                keep = tile_o > kth
                cand_o[...] = jnp.where(keep, tile_o, EMPTY)
                cand_i[...] = jnp.where(keep, tile_i, -1)

    @pl.when(page == page_count - 1)
    def _finish():
        @pl.when(jnp.any(cand_o[...] > tau[...]))
        def _last_flush():
            asc_o, asc_i = _sort(cand_o[...], cand_i[...], False)
            take = _better(asc_o, asc_i, top_o[...], top_i[...])
            merged_o, merged_i = _merge_desc(jnp.where(take, asc_o, top_o[...]),
                                               jnp.where(take, asc_i, top_i[...]))
            top_o[...] = merged_o
            top_i[...] = merged_i
        out[...] = top_i[...][:, :16]


def _tc(q, weights, keys, scales, lengths):
    token_count, page_count, page_size, head_dim = keys.shape
    groups = (token_count + 7) // 8
    padded = groups * 8
    q = jnp.pad(q, ((0, padded - token_count), (0, 0), (0, 0)))
    weights = jnp.pad(weights, ((0, padded - token_count), (0, 0)))
    keys = jnp.pad(keys, ((0, padded - token_count), (0, 0), (0, 0), (0, 0)))
    scales = jnp.pad(scales, ((0, padded - token_count), (0, 0), (0, 0)))
    lengths = jnp.pad(lengths, (0, padded - token_count))
    q = q.reshape(groups, 8, q.shape[1], head_dim)
    weights = weights.reshape(groups, 8, weights.shape[1])
    keys = keys.reshape(groups, 8, page_count, page_size, head_dim)
    scales = scales.reshape(groups, 8, page_count, page_size).transpose(0, 2, 1, 3)

    def kernel(*args):
        return _topk_kernel(*args, group_count=groups, page_count=page_count,
                            token_count=token_count)

    result = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[
                pl.BlockSpec((None, 8, q.shape[2], head_dim), lambda g, p, _: (g, 0, 0, 0)),
                pl.BlockSpec((None, 8, None, 128, head_dim), lambda g, p, _: (g, 0, p, 0, 0)),
                pl.BlockSpec((None, None, 8, 128), lambda g, p, _: (g, p, 0, 0)),
                pl.BlockSpec((None, 8, weights.shape[2]), lambda g, p, _: (g, 0, 0)),
            ],
            out_specs=pl.BlockSpec((None, 8, 16), lambda g, p, _: (g, 0, 0)),
            grid=(groups, page_count),
            scratch_shapes=[pltpu.VMEM((8, 128), jnp.int32) for _ in range(5)],
        ),
        out_shape=jax.ShapeDtypeStruct((groups, 8, 16), jnp.int32),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "arbitrary"),
            disable_bounds_checks=True),
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else None,
    )(lengths, q, keys, scales, weights)
    return result.reshape(padded, 16)[:token_count]


def _direct_kernel(lengths, q, keys, scales, weights, out, score_refs,
                   page_count, token_count):
    g = pl.program_id(0)
    length_vec = jnp.concatenate([
        jnp.full((1, 128), lengths[g * 8 + b], jnp.int32) for b in range(8)
    ], axis=0)
    for page in range(page_count):
        score_rows = []
        for b in range(8):
            def _score_one():
                dots = jnp.einsum("hd,kd->hk", q[b], keys[b, page].astype(q.dtype),
                                  preferred_element_type=jnp.float32)
                score = (jnp.maximum(dots, 0.0) * weights[b][:, None]).sum(axis=0)
                return score * scales[b, page]
            if token_count % 8:
                score = lax.cond(g * 8 + b < token_count, _score_one,
                                 lambda: jnp.zeros((128,), jnp.float32))
            else:
                score = _score_one()
            score_rows.append(score)
        score_refs[page] = jnp.stack(score_rows, axis=0)

    def _tree(lo, hi, descending):
        if hi - lo == 1:
            idx = lo * 128 + _lanes()
            valid = idx < length_vec
            ords = _ord(score_refs[lo], valid)
            idx = jnp.where(valid, idx, -1)
            return _sort(ords, idx, descending)
        mid = (lo + hi) // 2
        left_o, left_i = _tree(lo, mid, True)
        right_o, right_i = _tree(mid, hi, False)
        take = _better(right_o, right_i, left_o, left_i)
        merged_o = jnp.where(take, right_o, left_o)
        merged_i = jnp.where(take, right_i, left_i)
        for j in range(6, -1, -1):
            merged_o, merged_i = _stage(merged_o, merged_i, 1 << j, None, descending)
        return merged_o, merged_i

    _, top_i = _tree(0, page_count, True)
    out[...] = top_i[:, :16]


def _tc_direct(q, weights, keys, scales, lengths):
    token_count, page_count, page_size, head_dim = keys.shape
    groups = (token_count + 7) // 8
    padded = groups * 8
    q = jnp.pad(q, ((0, padded - token_count), (0, 0), (0, 0)))
    weights = jnp.pad(weights, ((0, padded - token_count), (0, 0)))
    keys = jnp.pad(keys, ((0, padded - token_count), (0, 0), (0, 0), (0, 0)))
    scales = jnp.pad(scales, ((0, padded - token_count), (0, 0), (0, 0)))
    lengths = jnp.pad(lengths, (0, padded - token_count))
    q = q.reshape(groups, 8, q.shape[1], head_dim)
    weights = weights.reshape(groups, 8, weights.shape[1])
    keys = keys.reshape(groups, 8, page_count, page_size, head_dim)
    scales = scales.reshape(groups, 8, page_count, page_size)

    def kernel(*args):
        return _direct_kernel(*args, page_count=page_count, token_count=token_count)

    result = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[
                pl.BlockSpec((None, 8, q.shape[2], head_dim), lambda g, _: (g, 0, 0, 0)),
                pl.BlockSpec((None, 8, page_count, 128, head_dim), lambda g, _: (g, 0, 0, 0, 0)),
                pl.BlockSpec((None, 8, page_count, 128), lambda g, _: (g, 0, 0, 0)),
                pl.BlockSpec((None, 8, weights.shape[2]), lambda g, _: (g, 0, 0)),
            ],
            out_specs=pl.BlockSpec((None, 8, 16), lambda g, _: (g, 0, 0)),
            grid=(groups,),
            scratch_shapes=[pltpu.VMEM((page_count, 8, 128), jnp.float32)],
        ),
        out_shape=jax.ShapeDtypeStruct((groups, 8, 16), jnp.int32),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",), disable_bounds_checks=True),
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else None,
    )(lengths, q, keys, scales, weights)
    return result.reshape(padded, 16)[:token_count]


def _grouped_kernel(lengths, q, keys, scales, weights, out, score_refs,
                    page_count):
    g = pl.program_id(0)

    @pl.when(lengths[g * 8] >= 0)
    def _active():
        length_vec = jnp.concatenate([
            jnp.full((1, 128), lengths[g * 8 + b], jnp.int32) for b in range(8)
        ], axis=0)
        head_count = q.shape[1]
        head_dim = q.shape[2]
        q_rows = q[...].transpose(1, 0, 2).reshape(8 * head_count, head_dim)
        for page in range(page_count):
            dots = jnp.einsum("nd,md->nm", q_rows, keys[page].astype(q.dtype),
                              preferred_element_type=jnp.float32)
            by_head = dots.reshape(head_count, 8, 128)
            acc = jnp.maximum(by_head[0], 0.0) * weights[:, 0:1]
            for h in range(1, head_count):
                acc += jnp.maximum(by_head[h], 0.0) * weights[:, h:h + 1]
            score_refs[page] = acc * scales[page][None, :]

        def _tree(lo, hi, descending):
            if hi - lo == 1:
                idx = lo * 128 + _lanes()
                valid = idx < length_vec
                ords = _ord(score_refs[lo], valid)
                idx = jnp.where(valid, idx, -1)
                return _sort(ords, idx, descending)
            mid = (lo + hi) // 2
            left_o, left_i = _tree(lo, mid, True)
            right_o, right_i = _tree(mid, hi, False)
            take = _better(right_o, right_i, left_o, left_i)
            merged_o = jnp.where(take, right_o, left_o)
            merged_i = jnp.where(take, right_i, left_i)
            for j in range(6, -1, -1):
                merged_o, merged_i = _stage(merged_o, merged_i, 1 << j, None, descending)
            return merged_o, merged_i

        _, top_i = _tree(0, page_count, True)
        out[...] = top_i[:, :16]

    @pl.when(lengths[g * 8] < 0)
    def _inactive():
        out[...] = jnp.full((8, 16), -1, jnp.int32)


def _tc_grouped(q, weights, keys, scales, lengths, cu_q_lens, seq_ids):
    token_count, num_heads, head_dim = q.shape
    page_count = keys.shape[1]
    num_seqs = cu_q_lens.shape[0] - 1
    groups = (token_count + 7) // 8 + num_seqs - 1
    token_ids = jnp.arange(token_count, dtype=jnp.int32)
    q_lens = cu_q_lens[1:] - cu_q_lens[:-1]
    counts = (q_lens + 7) // 8
    starts = jnp.cumsum(counts) - counts
    local = token_ids - cu_q_lens[seq_ids]
    token_blocks = starts[seq_ids] + local // 8
    slots = local % 8
    block_ids = jnp.arange(groups, dtype=jnp.int32)[:, None]
    slot_ids = jnp.arange(8, dtype=jnp.int32)[None, :]
    matches = ((token_blocks[None, None, :] == block_ids[:, :, None]) &
               (slots[None, None, :] == slot_ids[:, :, None]))
    token_map = jnp.sum(jnp.where(matches, token_ids + 1, 0), axis=2) - 1
    valid = token_map >= 0
    safe_map = jnp.maximum(token_map, 0)
    q_blocks = q[safe_map]
    weight_blocks = weights[safe_map]
    length_blocks = jnp.where(valid, lengths[safe_map], 0)
    length_blocks = jnp.where((length_blocks.reshape(groups, 8)[:, 0:1] == 0) &
                              (~valid.reshape(groups, 8)[:, 0:1]), -1,
                              length_blocks.reshape(groups, 8)).reshape(-1)
    seq_for_block = seq_ids[safe_map[:, 0]]
    seq_keys = keys[seq_for_block]
    seq_scales = scales[seq_for_block]

    def kernel(*args):
        return _grouped_kernel(*args, page_count=page_count)

    result = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[
                pl.BlockSpec((None, 8, num_heads, head_dim), lambda g, _: (g, 0, 0, 0)),
                pl.BlockSpec((None, page_count, 128, head_dim), lambda g, _: (g, 0, 0, 0)),
                pl.BlockSpec((None, page_count, 128), lambda g, _: (g, 0, 0)),
                pl.BlockSpec((None, 8, num_heads), lambda g, _: (g, 0, 0)),
            ],
            out_specs=pl.BlockSpec((None, 8, 16), lambda g, _: (g, 0, 0)),
            grid=(groups,),
            scratch_shapes=[pltpu.VMEM((page_count, 8, 128), jnp.float32)],
        ),
        out_shape=jax.ShapeDtypeStruct((groups, 8, 16), jnp.int32),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",), disable_bounds_checks=True),
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else None,
    )(length_blocks, q_blocks, seq_keys, seq_scales, weight_blocks)
    scatter_ids = jnp.where(valid, token_map, token_count).reshape(-1)
    output = jnp.full((token_count + 1, 16), -1, jnp.int32)
    output = output.at[scatter_ids].set(result.reshape(-1, 16))
    return output[:token_count]


@functools.partial(jax.jit, static_argnames=("head_dim",))
def _run(q, indexer_weights, cache_kv, seq_lens, page_indices, cu_q_lens,
         distribution, head_dim):
    num_pages, page_groups, packing, width = cache_kv.shape
    page_size = page_groups * packing
    flat = cache_kv.reshape(num_pages, page_size, width)
    keys = lax.bitcast_convert_type(flat[:, :, :head_dim], jnp.float8_e4m3fn)
    scales = lax.bitcast_convert_type(
        flat[:, :, head_dim], jnp.float8_e8m0fnu).astype(jnp.float32)
    num_seqs = seq_lens.shape[0]
    pages_per_seq = page_indices.shape[0] // num_seqs
    max_kv_len = pages_per_seq * page_size
    token_ids = jnp.arange(q.shape[0], dtype=jnp.int32)
    seq_mask = token_ids[:, None] >= cu_q_lens[None, 1:]
    seq_mask = jnp.where(jnp.arange(num_seqs)[None, :] < distribution[2],
                         seq_mask, False)
    seq_ids = jnp.sum(seq_mask, axis=1)
    page_table = page_indices.reshape(num_seqs, pages_per_seq)[seq_ids]
    seq_keys = keys[page_table]
    seq_scales = scales[page_table]
    q_lens = cu_q_lens[seq_ids + 1] - cu_q_lens[seq_ids]
    query_positions = seq_lens[seq_ids] - q_lens + token_ids - cu_q_lens[seq_ids]
    lengths = jnp.minimum(seq_lens[seq_ids], query_positions + 1)
    if q.shape[0] == num_seqs:
        top_indices = _tc_direct(q, indexer_weights, seq_keys, seq_scales, lengths)
    else:
        unique_pages = page_indices.reshape(num_seqs, pages_per_seq)
        unique_keys = keys[unique_pages]
        unique_scales = scales[unique_pages]
        top_indices = _tc_grouped(q, indexer_weights, unique_keys, unique_scales,
                                  lengths, cu_q_lens, seq_ids)
    return jnp.sort(top_indices.astype(jnp.int32), axis=-1)


def run(q, indexer_weights, cache_kv, seq_lens, page_indices, cu_q_lens,
        distribution):
    return _run(q, indexer_weights, cache_kv, seq_lens, page_indices,
                cu_q_lens, distribution, q.shape[-1])

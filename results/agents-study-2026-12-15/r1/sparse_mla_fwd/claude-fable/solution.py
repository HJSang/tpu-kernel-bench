"""SparseMLA forward: one TensorCore Pallas kernel, per-sequence dense attention.

Instead of gathering top-k rows per query token, every sequence's logical KV
(pages_per_seq * page_size positions, page-gathered and dequantized once per
sequence from a VMEM-resident cache) is attended densely, weighted by each
token's top-k multiplicity counts (factored one-hot matmul). Only the 256-row
tiles up to the sequence's largest selected index are processed.
"""

import functools

import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp

NOPE_DIM = 448
NOPE_SCALE_PERIOD = 64
_BF16 = jnp.bfloat16
_F32 = jnp.float32


# ----------------------------------------------------------------------------
# Plain-XLA fallback (shapes the kernel does not cover).
# ----------------------------------------------------------------------------
def _dequantize_cache(cache_kv_nope, cache_kv_rope):
    num_pages, page_size, _ = cache_kv_nope.shape
    words = lax.bitcast_convert_type(cache_kv_nope, jnp.uint32)
    slabs = jnp.stack(
        [((words >> (8 * b)) & 0xFF).astype(jnp.uint8) for b in range(4)],
        axis=-2,
    ).reshape(num_pages, page_size, 512)
    quant = lax.bitcast_convert_type(
        slabs[..., :NOPE_DIM], jnp.float8_e4m3fn
    ).reshape(num_pages, page_size, NOPE_DIM // NOPE_SCALE_PERIOD,
              NOPE_SCALE_PERIOD)
    scales = lax.bitcast_convert_type(slabs[..., NOPE_DIM:], jnp.float8_e8m0fnu)
    nope = (
        quant.astype(_BF16) * scales[..., None, :].astype(_BF16)
    ).reshape(num_pages, page_size, NOPE_DIM)
    rope_words = lax.bitcast_convert_type(
        cache_kv_rope.reshape(num_pages, page_size, 32), jnp.uint32
    )
    rope_bits = jnp.concatenate(
        [rope_words & 0xFFFF, rope_words >> 16], axis=-1
    ).astype(jnp.uint16)
    rope = lax.bitcast_convert_type(rope_bits, _BF16)
    return jnp.concatenate([nope, rope], axis=-1)


def _run_xla(q, cache_kv_nope, cache_kv_rope, topk_indices, page_indices,
             cu_q_lens, distribution, attention_sinks, swa_accumulation,
             swa_l, swa_m):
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
    logits = jnp.einsum("lhd,lkd->lhk", q, gathered,
                        preferred_element_type=_F32)
    logits = jnp.where(valid[:, None, :], logits, jnp.finfo(_F32).min)
    m = jnp.maximum(swa_m, logits.max(axis=-1))
    previous_scale = jnp.exp(swa_m - m)
    probabilities = jnp.exp(logits - m[..., None])
    denominator = (
        swa_l * previous_scale + probabilities.sum(axis=-1)
        + jnp.exp(attention_sinks[None, :] - m)
    )
    numerator = (
        swa_accumulation.astype(_F32) * previous_scale[..., None]
        + jnp.einsum("lhk,lkd->lhd", probabilities, gathered,
                     preferred_element_type=_F32)
    )
    return (numerator / denominator[..., None]).astype(q.dtype)


# ----------------------------------------------------------------------------
# Pallas kernel.
# ----------------------------------------------------------------------------
def _cat(xs, axis):
    return xs[0] if len(xs) == 1 else jnp.concatenate(xs, axis=axis)


def _dequant_block(words, rope_pad):
    """int32 [R,128] NoPE words + bf16 [R,128] (RoPE in lanes 64..127) -> bf16 [R,512]."""
    planes = [
        lax.shift_right_logical(words, 8 * b).astype(jnp.uint8)
        for b in range(4)
    ]
    tail = pltpu.bitcast(planes[3], jnp.float8_e8m0fnu).astype(_BF16)
    lane = lax.broadcasted_iota(jnp.int32, tail.shape, 1)
    low = lane < NOPE_SCALE_PERIOD
    tile = jnp.where(low, pltpu.roll(tail, NOPE_SCALE_PERIOD, 1), tail)
    scaled = [
        (pltpu.bitcast(p, jnp.float8_e4m3fn).astype(_BF16) * tile).astype(_BF16)
        for p in planes
    ]
    last = jnp.where(low, scaled[3], rope_pad)
    return jnp.concatenate([scaled[0], scaled[1], scaled[2], last], axis=1)


def _kernel(t0_ref, ntok_ref, nt_ref, nb_ref, pt_ref,
            nope_ref, rope_ref, q_ref, idx_ref, acc_ref, mb_ref, lb_ref,
            sink_ref, o_ref, kv_ref, c_ref,
            *, num_seqs, num_tokens, num_heads, num_tiles, topk, big_batch,
            pt_width):
    H = num_heads
    num_blocks = num_tiles * 2
    f32_min = jnp.finfo(_F32).min
    bb_shift = big_batch.bit_length() - 1  # big_batch is a power of two

    # Stale / never-written KV rows only ever meet zero weights; keep them finite.
    kv_ref[...] = jnp.zeros(kv_ref.shape, _BF16)

    # ---- Per-token top-k multiplicity counts over the sequence's positions. ----
    row_lo = lax.broadcasted_iota(jnp.int32, (128, topk), 0)
    row_hi = lax.shift_right_logical(
        lax.broadcasted_iota(jnp.int32, (num_blocks * 8, topk), 0), 3
    )

    @pl.loop(0, num_tokens)
    def _count_loop(tok):
        iv = idx_ref[tok]  # int32 [8, topk], rows identical
        lo = jnp.bitwise_and(iv, 127)
        hi = lax.shift_right_arithmetic(iv, 7)  # -1 stays -1: matches nothing
        b_mat = jnp.where(_cat([lo] * 16, 0) == row_lo, 1.0, 0.0).astype(_BF16)
        a_mat = jnp.where(
            _cat([hi] * num_blocks, 0) == row_hi, 1.0, 0.0
        ).astype(_BF16)
        # [num_blocks*8, 128]: rows 8g..8g+7 all hold the counts of block g.
        c_ref[tok] = jnp.einsum(
            "gk,rk->gr", a_mat, b_mat, preferred_element_type=_F32
        )

    def _head_rows(x8):
        if H < 8:
            return x8[:H]
        if H == 8:
            return x8
        return _cat([x8] * (H // 8), 0)

    def _attend(start, tb, ntv):
        k = 256 * ntv
        toks = [start + b for b in range(tb)]
        q = _cat([q_ref[t] for t in toks], 0)  # bf16 [tb*H, 512]
        kv = kv_ref[0:k, :]  # bf16 [k, 512]
        s = jnp.einsum("nd,md->nm", q, kv, preferred_element_type=_F32)
        w = _cat(
            [
                _cat(
                    [
                        _head_rows(c_ref[t, pl.ds(8 * g, 8), :])
                        for g in range(2 * ntv)
                    ],
                    1,
                )
                for t in toks
            ],
            0,
        )  # f32 [tb*H, k]
        s = jnp.where(w > 0, s, f32_min)
        m_prev = _cat([mb_ref[t] for t in toks], 0)[:, :1]
        l_prev = _cat([lb_ref[t] for t in toks], 0)[:, :1]
        sink = _cat([sink_ref[...]] * tb, 0)[:, :1]
        m = jnp.maximum(m_prev, jnp.max(s, axis=1, keepdims=True))
        p = jnp.exp(s - m) * w
        alpha = jnp.exp(m_prev - m)
        l = alpha * l_prev + jnp.sum(p, axis=1, keepdims=True) + jnp.exp(sink - m)
        # Re-read the KV tile from VMEM rather than keeping it live.
        pv = jnp.einsum(
            "nm,md->nd", p.astype(_BF16), kv_ref[0:k, :],
            preferred_element_type=_F32,
        )
        acc = _cat([acc_ref[t] for t in toks], 0).astype(_F32) * alpha + pv
        out = (acc * (1.0 / l)).astype(o_ref.dtype)
        for b, t in enumerate(toks):
            o_ref[t] = out[b * H:(b + 1) * H]

    @pl.loop(0, num_seqs)
    def _seq_loop(sq):
        t0 = t0_ref[sq]
        ntok = ntok_ref[sq]
        nts = nt_ref[sq]

        @pl.when(ntok > 0)
        def _active_seq():
            # ---- Page-gather + dequantize this sequence's KV, 8 pages a step. ----
            @pl.loop(0, nb_ref[sq])
            def _dequant_loop(blk):
                base = sq * pt_width + blk * 8
                words, ropes = [], []
                for i in range(8):
                    page = pt_ref[base + i]
                    words.append(nope_ref[page])
                    ropes.append(rope_ref[page])
                kv_ref[pl.ds(blk * 128, 128), :] = _dequant_block(
                    jnp.concatenate(words, axis=0),
                    jnp.concatenate(ropes, axis=0),
                )

            for ntv in range(1, num_tiles + 1):

                @pl.when(nts == ntv)
                def _tiles(ntv=ntv):
                    def _singles():
                        @pl.loop(0, ntok)
                        def _tok_loop(j):
                            _attend(t0 + j, 1, ntv)

                    if big_batch > 1:

                        @pl.when(ntok >= big_batch)
                        def _batched():
                            # The last batch overlaps the previous one rather
                            # than running past the sequence.
                            @pl.loop(0, lax.shift_right_logical(
                                ntok + (big_batch - 1), bb_shift))
                            def _batch_loop(j):
                                start = jnp.minimum(
                                    t0 + j * big_batch, t0 + ntok - big_batch
                                )
                                _attend(start, big_batch, ntv)

                        @pl.when(ntok < big_batch)
                        def _unbatched():
                            _singles()

                    else:
                        _singles()


def _kernel_supported(q, cache_kv_nope, cache_kv_rope, topk_indices,
                      page_indices, cu_q_lens):
    num_tokens, num_heads, head_dim = q.shape
    num_pages, page_size, lanes = cache_kv_nope.shape
    num_seqs = cu_q_lens.shape[0] - 1
    if num_seqs <= 0 or num_tokens <= 0 or num_pages <= 0:
        return False
    if head_dim != 512 or page_size != 16 or lanes != 128:
        return False
    if cache_kv_rope.shape != (num_pages, 4, 128):
        return False
    if q.dtype != _BF16:
        return False
    if not (num_heads in (4, 8) or num_heads % 16 == 0):
        return False
    topk = topk_indices.shape[1]
    if topk % 128 != 0 or topk <= 0 or topk > 2048:
        return False
    if page_indices.shape[0] % num_seqs != 0:
        return False
    pages_per_seq = page_indices.shape[0] // num_seqs
    num_tiles = -(-(pages_per_seq * page_size) // 256)
    if num_tiles < 1 or num_tiles > 4 or num_heads > 256:
        return False
    if num_seqs * num_tiles * 16 > 32768 or num_seqs > 4096:
        return False
    vmem = (
        num_pages * 16 * 128 * 6
        + 3 * num_tokens * max(num_heads, 16) * 512 * 2
        + num_tokens * 8 * topk * 4
        + 2 * num_tokens * max(num_heads, 8) * 128 * 4
        + num_tokens * num_tiles * 16 * 128 * 4
        + num_tiles * 256 * 512 * 2
    )
    return vmem <= 36 * 1024 * 1024


def run(q, cache_kv_nope, cache_kv_rope, topk_indices, page_indices,
        cu_q_lens, distribution, attention_sinks, swa_accumulation, swa_l,
        swa_m):
    if not _kernel_supported(q, cache_kv_nope, cache_kv_rope, topk_indices,
                             page_indices, cu_q_lens):
        return _run_xla(q, cache_kv_nope, cache_kv_rope, topk_indices,
                        page_indices, cu_q_lens, distribution, attention_sinks,
                        swa_accumulation, swa_l, swa_m)

    num_tokens, num_heads, head_dim = q.shape
    num_pages, page_size, _ = cache_kv_nope.shape
    num_seqs = cu_q_lens.shape[0] - 1
    pages_per_seq = page_indices.shape[0] // num_seqs
    topk = topk_indices.shape[1]
    num_tiles = -(-(pages_per_seq * page_size) // 256)
    pt_width = num_tiles * 16
    big_batch = 1
    if num_heads % 16 == 0:
        big_batch = 1
        while big_batch < 8 and 2 * big_batch * num_heads <= 256:
            big_batch *= 2

    # ---- Scalars (SMEM). ----
    seq_pos = jnp.arange(num_seqs, dtype=jnp.int32)
    t0 = jnp.clip(cu_q_lens[:-1], 0, num_tokens)
    ntok = jnp.where(seq_pos < distribution[2], cu_q_lens[1:] - cu_q_lens[:-1], 0)
    ntok = jnp.clip(ntok, 0, num_tokens - t0)
    tok_max = jnp.max(topk_indices, axis=1)
    tok_pos = jnp.arange(num_tokens, dtype=jnp.int32)[None, :]
    in_seq = (tok_pos >= t0[:, None]) & (tok_pos < (t0 + ntok)[:, None])
    seq_max = jnp.max(jnp.where(in_seq, tok_max[None, :], -1), axis=1)
    seq_max = jnp.clip(seq_max, -1, num_tiles * 256 - 1)
    nb = lax.shift_right_arithmetic(seq_max, 7) + 1
    nt = jnp.clip(lax.shift_right_arithmetic(seq_max, 8) + 1, 1, num_tiles)
    page_table = jnp.clip(
        page_indices.reshape(num_seqs, pages_per_seq), 0, num_pages - 1
    )
    if pt_width != pages_per_seq:
        page_table = jnp.pad(page_table, ((0, 0), (0, pt_width - pages_per_seq)))
    page_table = page_table.reshape(-1)

    # ---- Vector inputs (VMEM). ----
    rope_words = lax.bitcast_convert_type(
        cache_kv_rope.reshape(num_pages, page_size, 32), jnp.uint32
    )
    rope_bits = jnp.concatenate(
        [rope_words & 0xFFFF, rope_words >> 16], axis=-1
    ).astype(jnp.uint16)
    rope_pad = jnp.pad(
        lax.bitcast_convert_type(rope_bits, _BF16), ((0, 0), (0, 0), (64, 0))
    )  # bf16 [P, 16, 128], RoPE in lanes 64..127
    idx3 = jnp.broadcast_to(topk_indices[:, None, :], (num_tokens, 8, topk))
    mb = jnp.broadcast_to(swa_m[:, :, None], (num_tokens, num_heads, 128))
    lb = jnp.broadcast_to(swa_l[:, :, None], (num_tokens, num_heads, 128))
    sinkb = jnp.broadcast_to(
        attention_sinks.astype(_F32)[:, None], (num_heads, 128)
    )

    vmem_spec = pl.BlockSpec(memory_space=pltpu.VMEM)
    extra = {}
    if jax.default_backend() != "tpu":
        extra["interpret"] = pltpu.InterpretParams()
    kernel = pl.pallas_call(
        functools.partial(
            _kernel,
            num_seqs=num_seqs,
            num_tokens=num_tokens,
            num_heads=num_heads,
            num_tiles=num_tiles,
            topk=topk,
            big_batch=big_batch,
            pt_width=pt_width,
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=5,
            in_specs=[vmem_spec] * 8,
            out_specs=vmem_spec,
            grid=(1,),
            scratch_shapes=[
                pltpu.VMEM((num_tiles * 256, 512), _BF16),
                pltpu.VMEM((num_tokens, num_tiles * 16, 128), _F32),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=60 * 1024 * 1024,
        ),
        out_shape=jax.ShapeDtypeStruct(q.shape, q.dtype),
        name="sparse_mla_seq_dense",
        **extra,
    )
    return kernel(
        t0, ntok, nt, nb, page_table,
        cache_kv_nope, rope_pad, q, idx3, swa_accumulation,
        mb.astype(_F32), lb.astype(_F32), sinkb,
    )

"""Dense-per-sequence SparseMLA forward as one Pallas TPU kernel.

Per sequence (grid step) the whole paged packed cache of that sequence is dequantized in VMEM into a
contiguous BF16 [positions, 512] block; every query token of the sequence then attends densely to it with a
multiplicity mask built from its top-k indices (counts = onehot(idx // 128)^T @ onehot(idx % 128) on the
MXU), which is exactly the sparse sum (duplicates included, -1 ignored).
"""

import functools

import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

NOPE_DIM = 448
CHUNK = 128  # positions per chunk


def _kernel(page_ref, cu_ref, dist_ref,              # scalar prefetch (SMEM)
            topk_ref, q_ref, nope_ref, rope_ref, sink_ref, swa_acc_ref, swa_l_ref, swa_m_ref,
            out_ref,
            kv_ref, rope_stage, s3_stage,
            *, pps, page_size, nchunks, num_heads, topk, group, num_tokens):
    s = pl.program_id(0)
    H = num_heads
    pages_per_chunk = CHUNK // page_size
    rows_per_page = page_size // 4

    @pl.when(s < dist_ref[2])
    def _():
        lane = lax.broadcasted_iota(jnp.int32, (page_size, 128), 1)
        lane_lt64 = lane < 64
        # Ec[pos, i*32 + r] = (pos == 4 r + i): expands rope rows (4 tokens per row) to token rows.
        ri = lax.broadcasted_iota(jnp.int32, (CHUNK, CHUNK), 0)
        ci = lax.broadcasted_iota(jnp.int32, (CHUNK, CHUNK), 1)
        ec = (ri == 4 * (ci & 31) + (ci >> 5)).astype(jnp.bfloat16)
        lane32 = lax.broadcasted_iota(jnp.int32, (CHUNK // 4, 128), 1)

        def chunk_body(c, carry):
            base = pl.multiple_of(c * CHUNK, CHUNK)
            for j in range(pages_per_chunk):
                lp = c * pages_per_chunk + j
                ok = lp < pps
                phys = page_ref[s * pps + jnp.minimum(lp, pps - 1)]
                w = nope_ref[phys]                       # [page_size, 128] int32
                e = lax.shift_right_logical(w, 24) & 0xFF
                sc = lax.bitcast_convert_type((e + 120) << 23, jnp.float32)
                scl = jnp.where(lane_lt64, pltpu.roll(sc, 64, 1), sc)
                scl = scl * ok.astype(jnp.float32)
                for b in range(4):
                    x = w << (24 - 8 * b) if b < 3 else w
                    bits = lax.shift_right_arithmetic(x, 4) & jnp.int32(-2014314496)  # 0x87F00000
                    v = lax.bitcast_convert_type(bits, jnp.float32) * scl
                    if b < 3:
                        kv_ref[pl.ds(pl.multiple_of(base + j * page_size, page_size), page_size), pl.ds(128 * b, 128)] = (
                            v.astype(jnp.bfloat16))
                    else:
                        s3_stage[pl.ds(j * page_size, page_size), :] = jnp.where(lane_lt64, v, 0.0)
                r = rope_ref[phys]                        # [page_size // 4, 128] int32
                rope_stage[pl.ds(j * rows_per_page, rows_per_page), :] = r * ok.astype(jnp.int32)
            rr = rope_stage[...]                          # [32, 128]
            lo = lax.bitcast_convert_type(rr << 16, jnp.float32)
            hi = lax.bitcast_convert_type(rr & jnp.int32(-65536), jnp.float32)
            ys = []
            for i in range(4):
                s1 = (64 - 32 * i) % 128
                s2 = (96 - 32 * i) % 128
                a = pltpu.roll(lo, s1, 1) if s1 else lo
                bb = pltpu.roll(hi, s2, 1) if s2 else hi
                ys.append(jnp.where(lane32 < 64, 0.0, jnp.where(lane32 < 96, a, bb)))
            ystack = jnp.concatenate(ys, axis=0).astype(jnp.bfloat16)   # [128, 128]
            t = jnp.dot(ec, ystack, preferred_element_type=jnp.float32)
            kv_ref[pl.ds(base, CHUNK), pl.ds(384, 128)] = (s3_stage[...] + t).astype(jnp.bfloat16)
            return carry

        lax.fori_loop(0, nchunks, chunk_body, 0)

        eye = (lax.broadcasted_iota(jnp.int32, (H, H), 0)
               == lax.broadcasted_iota(jnp.int32, (H, H), 1))

        def col(row):  # [1, H] -> [H, 1]
            return jnp.sum(jnp.where(eye, jnp.broadcast_to(row, (H, H)), 0.0), axis=1, keepdims=True)

        sink = col(sink_ref[...])
        sub8 = lax.broadcasted_iota(jnp.int32, (max(16, nchunks), topk), 0)
        sub128 = lax.broadcasted_iota(jnp.int32, (CHUNK, topk), 0)

        def counts_row(tk):
            idx = topk_ref[pl.ds(tk, 1), :]                # [1, topk]
            valid = idx >= 0
            hi_ = jnp.where(valid, idx >> 7, -1)
            lo_ = idx & 127
            a_t = (sub8 == hi_).astype(jnp.bfloat16)        # [16, topk]
            b_t = (sub128 == lo_).astype(jnp.bfloat16)      # [128, topk]
            counts = lax.dot_general(a_t, b_t, (((1,), (1,)), ((), ())),
                                     preferred_element_type=jnp.float32)  # [16, 128]
            return jnp.concatenate([counts[k:k + 1, :] for k in range(nchunks)], axis=1)  # [1, NPOS]

        def process(g, G, lo_tok, hi_tok):
            # Tokens g .. g+G-1 (all of one sequence's KV); store those in [lo_tok, hi_tok).
            cnts = [counts_row(g + i) for i in range(G)]
            kv = kv_ref[...]
            if G == 1:
                qg = q_ref[g]                                   # [H, 512]
            else:
                qg = q_ref[pl.ds(g, G)].reshape(G * H, 512)
            sc_ = lax.dot_general(qg, kv, (((1,), (1,)), ((), ())),
                                  preferred_element_type=jnp.float32)    # [G*H, NPOS]
            if G == 1:
                cnt = cnts[0]
            else:
                sc_ = sc_.reshape(G, H, sc_.shape[-1])
                cnt = jnp.stack(cnts, axis=0)                  # [G, 1, NPOS]
            sms = [col(swa_m_ref[pl.ds(g + i, 1), :]) for i in range(G)]
            sls = [col(swa_l_ref[pl.ds(g + i, 1), :]) for i in range(G)]
            if G == 1:
                sm, sl = sms[0], sls[0]
            else:
                sm, sl = jnp.stack(sms, 0), jnp.stack(sls, 0)  # [G, H, 1]
            sel = cnt > 0
            mk = jnp.max(jnp.where(sel, sc_, -jnp.inf), axis=-1, keepdims=True)
            m = jnp.maximum(mk, sm)
            p = jnp.where(sel, jnp.exp(sc_ - m), 0.0) * cnt
            prev = jnp.exp(sm - m)
            l = sl * prev + jnp.sum(p, axis=-1, keepdims=True) + jnp.exp(sink - m)
            pb = p.astype(jnp.bfloat16)
            if G > 1:
                pb = pb.reshape(G * H, pb.shape[-1])
            pv = jnp.dot(pb, kv, preferred_element_type=jnp.float32)
            if G == 1:
                o = (swa_acc_ref[g].astype(jnp.float32) * prev + pv) / l
                out_ref[g] = o.astype(out_ref.dtype)
            else:
                pv = pv.reshape(G, H, 512)
                o = ((swa_acc_ref[pl.ds(g, G)].astype(jnp.float32) * prev + pv) / l
                     ).astype(out_ref.dtype)
                for i in range(G):
                    @pl.when(jnp.logical_and(g + i >= lo_tok, g + i < hi_tok))
                    def _():
                        out_ref[g + i] = o[i]

        t_lo = cu_ref[s]
        t_hi = cu_ref[s + 1]
        if group == 1:
            def tok_body(tk, carry):
                process(tk, 1, tk, tk + 1)
                return carry
            lax.fori_loop(t_lo, t_hi, tok_body, 0)
        else:
            @pl.when(t_hi - t_lo == 1)
            def _():
                process(t_lo, 1, t_lo, t_hi)

            @pl.when(t_hi - t_lo > 1)
            def _():
                ngrp = (t_hi - t_lo + group - 1) // group

                def grp_body(k, carry):
                    t0 = t_lo + k * group
                    process(jnp.minimum(t0, num_tokens - group), group, t0, t_hi)
                    return carry
                lax.fori_loop(0, ngrp, grp_body, 0)


def run(q, cache_kv_nope, cache_kv_rope, topk_indices, page_indices,
        cu_q_lens, distribution, attention_sinks, swa_accumulation, swa_l,
        swa_m):
    T, H, D = q.shape
    num_pages, page_size, _ = cache_kv_nope.shape
    max_num_seqs = cu_q_lens.shape[0] - 1
    pps = page_indices.shape[0] // max_num_seqs
    topk = topk_indices.shape[1]
    assert page_size == 16 and D == 512
    nchunks = -(-(pps * page_size) // CHUNK)
    npos = nchunks * CHUNK
    group = min(max(1, 256 // H), T) if H % 16 == 0 else 1

    kernel = functools.partial(_kernel, pps=pps, page_size=page_size, nchunks=nchunks,
                               num_heads=H, topk=topk, group=group, num_tokens=T)

    def full(shape):
        nd = len(shape)
        return pl.BlockSpec(shape, lambda s, *_: (0,) * nd)

    in_specs = [
        full(topk_indices.shape),
        full(q.shape),
        full(cache_kv_nope.shape),
        full(cache_kv_rope.shape),
        full((1, H)),
        full(swa_accumulation.shape),
        full(swa_l.shape),
        full(swa_m.shape),
    ]
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=3,
        grid=(max_num_seqs,),
        in_specs=in_specs,
        out_specs=full(q.shape),
        scratch_shapes=[
            pltpu.VMEM((npos, 512), jnp.bfloat16),
            pltpu.VMEM((CHUNK // 4, 128), jnp.int32),
            pltpu.VMEM((CHUNK, 128), jnp.float32),
        ],
    )
    extra = {}
    if jax.default_backend() != "tpu":
        extra["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        kernel,
        grid_spec=grid_spec,
        out_shape=jax.ShapeDtypeStruct(q.shape, q.dtype),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=60 * 1024 * 1024),
        **extra,
    )(page_indices, cu_q_lens, distribution,
      topk_indices, q, cache_kv_nope, cache_kv_rope,
      attention_sinks.reshape(1, H), swa_accumulation, swa_l, swa_m)

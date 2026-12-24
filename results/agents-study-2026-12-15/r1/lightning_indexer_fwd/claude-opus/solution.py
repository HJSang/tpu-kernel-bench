"""Lightning Indexer forward: XLA page gather/dequant + one Pallas TPU kernel.

Kernel: grid over sequences.  Each step gets that sequence's gathered keys
(bf16, exact copy of FP8) and E8M0 scales, scores its tokens on the MXU
(f32 accumulation), applies weighted ReLU head reduction on the VPU in f32,
masks, and stores scores in a VMEM scratch laid out (groups, 8 tokens, L).
The last step runs an iterative top-16 (max, lowest index on ties) on dense
(8, L) tiles and writes ascending-sorted indices.
"""

import functools
import math

import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

TOP_K = 16
_NEG_INF = float("-inf")


def _kernel(cu_ref, sl_ref, q_ref, wt_ref, k_ref, sc_ref, o_ref, s_scr, *,
            num_tokens, num_heads, kv_len, kc, chunk, num_groups, num_seqs):
    s = pl.program_id(0)
    T, H, L = num_tokens, num_heads, kv_len

    @pl.when(s == 0)
    def _init():
        s_scr[...] = jnp.full(s_scr.shape, _NEG_INF, jnp.float32)

    cu0 = cu_ref[s]
    cu1 = cu_ref[s + 1]
    start = jnp.clip(cu0, 0, T)
    end = jnp.clip(cu1, start, T)
    seq_len = sl_ref[s]
    base_qpos = seq_len - (cu1 - cu0) - cu0  # query position = base_qpos + t

    lane_t = lax.broadcasted_iota(jnp.int32, (H, wt_ref.shape[1]), 1)
    sub8 = lax.broadcasted_iota(jnp.int32, (8, kc), 0)
    lane_kc = lax.broadcasted_iota(jnp.int32, (1, kc), 1)
    wt = wt_ref[...]

    def process(t0, nt):
        q = q_ref[pl.ds(t0, nt)].reshape(nt * H, q_ref.shape[-1])
        wcols = [jnp.sum(jnp.where(lane_t == t0 + k, wt, 0.0), axis=1,
                         keepdims=True) for k in range(nt)]
        for c in range(L // kc):
            lo = c * kc
            keys = k_ref[0, lo:lo + kc, :]
            d = lax.dot_general(q, keys, (((1,), (1,)), ((), ())),
                                preferred_element_type=jnp.float32)
            scale = sc_ref[0, :, lo:lo + kc]
            pos = lane_kc + lo
            vis_len = pos < seq_len
            for k in range(nt):
                t = t0 + k
                dk = d[k * H:(k + 1) * H]
                row = jnp.sum(jnp.maximum(dk, 0.0) * wcols[k], axis=0,
                              keepdims=True) * scale
                vis = vis_len & (pos <= base_qpos + t)
                row = jnp.where(vis, row, _NEG_INF)
                g = lax.shift_right_logical(t, 3)
                r = lax.bitwise_and(t, 7)
                cur = s_scr[g, :, lo:lo + kc]
                s_scr[g, :, lo:lo + kc] = jnp.where(sub8 == r, row, cur)

    if chunk > 1:
        n_full = lax.shift_right_logical(end - start, chunk.bit_length() - 1)

        def body_chunk(i, carry):
            process(start + i * chunk, chunk)
            return carry

        lax.fori_loop(0, n_full, body_chunk, 0)
        rem_start = start + n_full * chunk
    else:
        rem_start = start

    def body_one(t, carry):
        process(t, 1)
        return carry

    lax.fori_loop(rem_start, end, body_one, 0)

    @pl.when(s == num_seqs - 1)
    def _topk():
        pos = lax.broadcasted_iota(jnp.int32, (8, L), 1).astype(jnp.float32)
        lane = lax.broadcasted_iota(jnp.int32, (8, 128), 1)
        big = float(2 * L + 1024)
        for g in range(num_groups):
            sc0 = s_scr[g]

            def round_body(k, carry):
                sc, picked = carry
                m = jnp.max(sc, axis=1, keepdims=True)
                idx = jnp.min(jnp.where(sc == m, pos, big), axis=1,
                              keepdims=True)
                val = jnp.where(m == _NEG_INF, -1.0, idx)
                picked = jnp.where(lane == k, val, picked)
                sc = jnp.where(pos == idx, _NEG_INF, sc)
                return sc, picked

            picked0 = jnp.full((8, 128), big, jnp.float32)
            _, picked = lax.fori_loop(0, TOP_K, round_body, (sc0, picked0))
            # Ascending order by rank; invalid (-1) entries fill the front.
            res = jnp.full((8, 128), -1.0, jnp.float32)
            for k in range(TOP_K):
                v = jnp.sum(jnp.where(lane == k, picked, 0.0), axis=1,
                            keepdims=True)
                rank = jnp.sum(jnp.where(picked < v, 1.0, 0.0), axis=1,
                               keepdims=True)
                res = jnp.where((lane.astype(jnp.float32) == rank) & (v >= 0.0),
                                v, res)
            rows = min(8, T - g * 8)
            o_ref[g * 8:g * 8 + rows, :] = res[:rows, :TOP_K].astype(jnp.int32)


def _pallas_path(q, indexer_weights, cache_kv, seq_lens, page_indices,
                 cu_q_lens):
    T, H, D = q.shape
    num_pages, page_groups, packing, width = cache_kv.shape
    page_size = page_groups * packing
    S = seq_lens.shape[0]
    pps = page_indices.shape[0] // S
    L = pps * page_size
    aligned_dim = ((D + 127) // 128) * 128

    flat = cache_kv.reshape(num_pages, page_size, width)
    page_table = page_indices.reshape(S, pps)
    keys = lax.bitcast_convert_type(flat[:, :, :D][page_table],
                                    jnp.float8_e4m3fn)
    keys = keys.astype(jnp.bfloat16).reshape(S, L, D)
    scales = lax.bitcast_convert_type(flat[:, :, aligned_dim],
                                      jnp.float8_e8m0fnu)
    scales = scales[page_table].astype(jnp.float32).reshape(S, 1, L)
    tp = ((T + 127) // 128) * 128
    wt = jnp.pad(indexer_weights.astype(jnp.float32).T, ((0, 0), (0, tp - T)))

    kc = 512 if L % 512 == 0 else (256 if L % 256 == 0 else 128)
    chunk = 4 if T >= 4 else 1
    num_groups = (T + 7) // 8

    kernel = functools.partial(
        _kernel, num_tokens=T, num_heads=H, kv_len=L, kc=kc, chunk=chunk,
        num_groups=num_groups, num_seqs=S)
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=2,
        grid=(S,),
        in_specs=[
            pl.BlockSpec((T, H, D), lambda s, cu, sl: (0, 0, 0)),
            pl.BlockSpec((H, tp), lambda s, cu, sl: (0, 0)),
            pl.BlockSpec((1, L, D), lambda s, cu, sl: (s, 0, 0)),
            pl.BlockSpec((1, 1, L), lambda s, cu, sl: (s, 0, 0)),
        ],
        out_specs=pl.BlockSpec((T, TOP_K), lambda s, cu, sl: (0, 0)),
        scratch_shapes=[pltpu.VMEM((num_groups, 8, L), jnp.float32)],
    )
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        kernel,
        grid_spec=grid_spec,
        out_shape=jax.ShapeDtypeStruct((T, TOP_K), jnp.int32),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=48 * 1024 * 1024),
        **kwargs,
    )(cu_q_lens.astype(jnp.int32), seq_lens.astype(jnp.int32), q, wt, keys,
      scales)


def run(q, indexer_weights, cache_kv, seq_lens, page_indices, cu_q_lens,
        distribution):
    del distribution
    return _pallas_path(q, indexer_weights, cache_kv, seq_lens, page_indices,
                        cu_q_lens)

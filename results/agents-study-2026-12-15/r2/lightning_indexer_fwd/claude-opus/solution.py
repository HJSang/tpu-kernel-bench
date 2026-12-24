"""Lightning indexer forward: XLA dequant (scale folded into bf16 keys) + one Pallas kernel.

Kernel: sequences are walked in order; each sequence's pages are DMA'd (double-buffered,
pages past seq_len skipped) into VMEM; per token, dots = q_t(H,D) @ keys^T on the MXU in
bf16 with f32 accumulation, weighted ReLU head-sum on the VPU in f32, causal mask, scores
kept in VMEM; then an exact iterative top-16 (lowest index wins ties) and an in-register
ascending sort of the 16 winners.
"""

import functools

import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

TOP_K = 16
NEG_INF = float("-inf")


def _kernel(pt_ref, sl_ref, cu_ref, q_ref, w_ref, keys_hbm, out_ref,
            kbuf, sem, scores, blk, *, num_tokens, num_seqs, pages_per_seq,
            page_size, chunk, max_kv):
    tp = scores.shape[0]
    nblk = tp // 8
    nchunks = max_kv // chunk

    def n_pages(s):
        return jnp.minimum((sl_ref[s] + page_size - 1) // page_size, pages_per_seq)

    def page_copy(s, p, slot):
        page = pt_ref[s * pages_per_seq + p]
        return pltpu.make_async_copy(
            keys_hbm.at[page],
            kbuf.at[slot, pl.ds(pl.multiple_of(p * page_size, page_size), page_size), :],
            sem.at[slot])

    def start_seq(s):
        slot = s % 2
        npg = n_pages(s)

        def body(p, c):
            @pl.when(p < npg)
            def _():
                page_copy(s, p, slot).start()
            return c
        lax.fori_loop(0, pages_per_seq, body, 0)

    def wait_seq(s):
        slot = s % 2
        npg = n_pages(s)

        def body(p, c):
            @pl.when(p < npg)
            def _():
                page_copy(s, p, slot).wait()
            return c
        lax.fori_loop(0, pages_per_seq, body, 0)

    start_seq(0)

    def block_body(b, s_loaded):
        blk[...] = jnp.full(blk.shape, NEG_INF, jnp.float32)
        for g in range(8):
            t = b * 8 + g
            s0 = jnp.maximum(s_loaded, 0)
            s_new = lax.while_loop(
                lambda s: jnp.logical_and(s < num_seqs, cu_ref[jnp.minimum(s + 1, num_seqs)] <= t),
                lambda s: s + 1, s0)
            valid = jnp.logical_and(t < num_tokens, s_new < num_seqs)
            s_tgt = jnp.where(valid, s_new, s_loaded)

            # Bring sequences (s_loaded, s_tgt] in: wait each, prefetch the next.
            def adv_body(s):
                s = s + 1
                wait_seq(s)

                @pl.when(s + 1 < num_seqs)
                def _():
                    start_seq(s + 1)
                return s
            lax.while_loop(lambda s: s < s_tgt, adv_body, s_loaded)
            s_loaded = s_tgt

            @pl.when(valid)
            def _():
                s = s_tgt
                slot = s % 2
                q_len = cu_ref[s + 1] - cu_ref[s]
                qpos = sl_ref[s] - q_len + t - cu_ref[s]
                tq = jnp.minimum(t, num_tokens - 1)
                qt = q_ref[tq]
                wt = w_ref[tq]
                for c in range(nchunks):
                    @pl.when(c * chunk <= qpos)
                    def _():
                        k = kbuf[slot, pl.ds(c * chunk, chunk), :]
                        d = lax.dot_general(
                            qt, k, (((1,), (1,)), ((), ())),
                            preferred_element_type=jnp.float32)
                        sc = jnp.sum(jnp.maximum(d, 0.0) * wt, axis=0, keepdims=True)
                        pos = c * chunk + lax.broadcasted_iota(jnp.int32, (1, chunk), 1)
                        blk[g:g + 1, c * chunk:(c + 1) * chunk] = jnp.where(
                            pos <= qpos, sc, NEG_INF)
        scores[pl.ds(pl.multiple_of(b * 8, 8), 8), :] = blk[...]
        return s_loaded

    s_last = lax.fori_loop(0, nblk, block_body, jnp.int32(-1))

    @pl.when(s_last + 1 < num_seqs)
    def _():
        wait_seq(s_last + 1)

    big = jnp.float32(2 ** 30)
    for b in range(nblk):
        x = scores[b * 8:(b + 1) * 8, :]
        pos = lax.broadcasted_iota(jnp.int32, x.shape, 1).astype(jnp.float32)
        lane = lax.broadcasted_iota(jnp.int32, (8, 128), 1)
        res = jnp.full((8, 128), -2.0, jnp.float32)
        for j in range(TOP_K):
            m = jnp.max(x, axis=1, keepdims=True)
            idx = jnp.min(jnp.where(x == m, pos, big), axis=1, keepdims=True)
            res = jnp.where(lane == j, jnp.where(m > NEG_INF, idx, -1.0), res)
            x = jnp.where(pos == idx, NEG_INF, x)
        out = jnp.full((8, 128), -1.0, jnp.float32)
        for j in range(TOP_K - 1, -1, -1):
            mx = jnp.max(res, axis=1, keepdims=True)
            out = jnp.where(lane == j, jnp.maximum(mx, -1.0), out)
            res = jnp.where(res == mx, -2.0, res)
        out = out.astype(jnp.int32)
        rows = min(8, num_tokens - b * 8)
        if rows > 0:
            out_ref[b * 8:b * 8 + rows, :] = out[:rows, :TOP_K]


@jax.jit
def run(q, indexer_weights, cache_kv, seq_lens, page_indices, cu_q_lens,
        distribution):
    del distribution
    num_tokens, num_heads, head_dim = q.shape
    num_pages, page_groups, packing, width = cache_kv.shape
    page_size = page_groups * packing
    num_seqs = seq_lens.shape[0]
    pages_per_seq = page_indices.shape[0] // num_seqs
    max_kv = pages_per_seq * page_size
    aligned_dim = ((head_dim + 127) // 128) * 128

    flat = cache_kv.reshape(num_pages, page_size, width)
    keys = lax.bitcast_convert_type(flat[:, :, :head_dim], jnp.float8_e4m3fn)
    scales = lax.bitcast_convert_type(
        flat[:, :, aligned_dim], jnp.float8_e8m0fnu).astype(jnp.float32)
    # Power-of-two scale folded in: exact in bf16, and commutes with ReLU / f32 rounding.
    keys = (keys.astype(jnp.float32) * scales[:, :, None]).astype(jnp.bfloat16)

    hp = ((num_heads + 15) // 16) * 16
    if hp != num_heads:  # zero heads: relu(0) * 0 adds exactly nothing
        q = jnp.pad(q, ((0, 0), (0, hp - num_heads), (0, 0)))
        indexer_weights = jnp.pad(indexer_weights, ((0, 0), (0, hp - num_heads)))
    w3 = indexer_weights.reshape(num_tokens, hp, 1)
    tp = ((num_tokens + 7) // 8) * 8
    chunk = next(c for c in (512, 256, 128, page_size) if max_kv % c == 0)

    kernel = functools.partial(
        _kernel, num_tokens=num_tokens, num_seqs=num_seqs,
        pages_per_seq=pages_per_seq, page_size=page_size, chunk=chunk,
        max_kv=max_kv)
    smem = pl.BlockSpec(memory_space=pltpu.SMEM)
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((num_tokens, TOP_K), jnp.int32),
        in_specs=[smem, smem, smem, vmem, vmem, pl.BlockSpec(memory_space=pl.ANY)],
        out_specs=vmem,
        scratch_shapes=[
            pltpu.VMEM((2, max_kv, head_dim), jnp.bfloat16),
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.VMEM((tp, max_kv), jnp.float32),
            pltpu.VMEM((8, max_kv), jnp.float32),
        ],
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=48 * 1024 * 1024),
        **kwargs,
    )(page_indices, seq_lens, cu_q_lens, q, w3, keys)

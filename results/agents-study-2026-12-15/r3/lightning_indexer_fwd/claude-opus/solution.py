"""Lightning Indexer forward: XLA gather/dequant + one Pallas TPU kernel (scores + top-16 + sort)."""

import functools

import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

TOP_K = 16
NEG = float("-inf")


def _kernel(cu_ref, sl_ref, q_ref, w_ref, kt_ref, out_ref, s_ref, *,
            n_tok, n_seq, tq, heads, ch, kv_len):
    s = pl.program_id(0)

    @pl.when(s == 0)
    def _init():
        s_ref[...] = jnp.full(s_ref.shape, NEG, jnp.float32)

    start = cu_ref[s]
    end = cu_ref[s + 1]
    seq_len = sl_ref[s]
    q_len = end - start
    nblk = (q_len + tq - 1) // tq
    rows8 = lax.broadcasted_iota(jnp.int32, (8, ch), 0)

    def block(j, carry):
        t0 = start + j * tq
        base = jnp.minimum(t0, n_tok - tq)
        qb = q_ref[pl.ds(base, tq)].reshape(tq * heads, q_ref.shape[-1])
        wb = w_ref[pl.ds(base, tq)].reshape(tq * heads, 1)
        row = lax.broadcasted_iota(jnp.int32, (tq, 1), 0)
        limit = jnp.minimum(seq_len - 1, seq_len - q_len + (base - start) + row)
        for c in range(kv_len // ch):
            kc = kt_ref[0, :, c * ch:(c + 1) * ch]
            d = jnp.dot(qb, kc, preferred_element_type=jnp.float32)
            y = jnp.maximum(d, 0.0) * wb
            sc = jnp.sum(y.reshape(tq, heads, ch), axis=1)
            pos = lax.broadcasted_iota(jnp.int32, (tq, ch), 1) + c * ch
            sc = jnp.where(pos <= limit, sc, NEG)
            for i in range(tq):
                tok = base + i

                @pl.when((tok >= start) & (tok < end))
                def _store():
                    b = tok // 8
                    r = tok % 8
                    tile = s_ref[b, :, c * ch:(c + 1) * ch]
                    s_ref[b, :, c * ch:(c + 1) * ch] = jnp.where(
                        rows8 == r, sc[i:i + 1, :], tile)
        return carry

    lax.fori_loop(0, nblk, block, 0)

    @pl.when(s == n_seq - 1)
    def _topk():
        iota = lax.broadcasted_iota(jnp.int32, (8, kv_len), 1).astype(jnp.float32)
        lane16 = lax.broadcasted_iota(jnp.int32, (8, TOP_K), 1)
        big = float(kv_len)
        for b in range(s_ref.shape[0]):
            sc = s_ref[b]
            cols = []
            for _ in range(TOP_K):
                m = jnp.max(sc, axis=1, keepdims=True)
                idx = jnp.min(jnp.where(sc == m, iota, big), axis=1, keepdims=True)
                sc = jnp.where(iota == idx, NEG, sc)
                cols.append(jnp.where(m > NEG, idx, -1.0))
            # Sorting network (odd-even transposition, 16 rounds) on 16 columns.
            for rnd in range(TOP_K):
                for a in range(rnd % 2, TOP_K - 1, 2):
                    lo = jnp.minimum(cols[a], cols[a + 1])
                    hi = jnp.maximum(cols[a], cols[a + 1])
                    cols[a], cols[a + 1] = lo, hi
            res = jnp.zeros((8, TOP_K), jnp.float32)
            for jj in range(TOP_K):
                res = jnp.where(lane16 == jj, cols[jj], res)
            res = res.astype(jnp.int32)
            r0 = b * 8
            r1 = min(n_tok, r0 + 8)
            out_ref[r0:r1, :] = res[:r1 - r0, :]


@functools.partial(jax.jit, static_argnames=())
def run(q, indexer_weights, cache_kv, seq_lens, page_indices, cu_q_lens,
        distribution):
    del distribution  # the reference ignores it
    n_tok, heads, head_dim = q.shape
    num_pages, page_groups, packing, width = cache_kv.shape
    page_size = page_groups * packing
    n_seq = seq_lens.shape[0]
    pps = page_indices.shape[0] // n_seq
    kv_len = pps * page_size
    aligned = ((head_dim + 127) // 128) * 128

    # Gather this batch's pages and dequantize (scale is a power of two: exact) to bf16, K^T layout.
    flat = cache_kv.reshape(num_pages, page_size, width)
    g = flat[page_indices.reshape(n_seq, pps)]
    keys = lax.bitcast_convert_type(g[..., :head_dim], jnp.float8_e4m3fn).astype(jnp.float32)
    scale = lax.bitcast_convert_type(g[..., aligned:aligned + 1],
                                     jnp.float8_e8m0fnu).astype(jnp.float32)
    kt = (keys * scale).astype(jnp.bfloat16).reshape(n_seq, kv_len, head_dim)
    kt = jnp.transpose(kt, (0, 2, 1))  # (S, D, L)

    w = indexer_weights.astype(jnp.float32)
    hp = ((heads + 15) // 16) * 16
    if hp != heads:  # zero heads contribute relu(0) * 0 = 0 exactly
        q = jnp.pad(q, ((0, 0), (0, hp - heads), (0, 0)))
        w = jnp.pad(w, ((0, 0), (0, hp - heads)))
    w = w[:, :, None]

    avg = n_tok / n_seq
    tq = 1 if avg <= 1.5 else (2 if avg <= 3 else 4)
    tq = max(1, min(tq, n_tok))
    ch = next((c for c in (512, 256, 128) if kv_len % c == 0), kv_len)
    nb = (n_tok + 7) // 8

    kernel = functools.partial(_kernel, n_tok=n_tok, n_seq=n_seq, tq=tq, heads=hp,
                               ch=ch, kv_len=kv_len)
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=2,
        grid=(n_seq,),
        in_specs=[
            pl.BlockSpec((n_tok, hp, head_dim), lambda s, cu, sl: (0, 0, 0)),
            pl.BlockSpec((n_tok, hp, 1), lambda s, cu, sl: (0, 0, 0)),
            pl.BlockSpec((1, head_dim, kv_len), lambda s, cu, sl: (s, 0, 0)),
        ],
        out_specs=pl.BlockSpec((n_tok, TOP_K), lambda s, cu, sl: (0, 0)),
        scratch_shapes=[pltpu.VMEM((nb, 8, kv_len), jnp.float32)],
    )
    return pl.pallas_call(
        kernel,
        grid_spec=grid_spec,
        out_shape=jax.ShapeDtypeStruct((n_tok, TOP_K), jnp.int32),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=48 * 1024 * 1024),
        **kwargs,
    )(cu_q_lens.astype(jnp.int32), seq_lens.astype(jnp.int32), q, w, kt)

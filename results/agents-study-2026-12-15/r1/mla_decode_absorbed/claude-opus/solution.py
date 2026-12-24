"""Absorbed MLA decode: XLA for the two small per-head projections, a Pallas flash-decode kernel for
attention that streams only the valid cache rows (manual multi-buffered DMA over a flattened chunk list)."""
import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

SCALE = (1.0 + 0.1 * np.log(40.0)) ** 2 / np.sqrt(192.0)
NBUF = 3  # cache chunk buffers (prefetch distance NBUF-1)


def _pick_tk(capacity):
    for tk in (512, 256, 128):
        if capacity % tk == 0:
            return tk
    return capacity


def _attn_kernel(lens_ref, offs_ref, cb_ref, cs_ref,          # scalar prefetch (SMEM)
                 qa_ref, qp_ref, ckv_hbm, kpe_hbm,             # inputs
                 out_ref,                                      # output
                 ckv_buf, kpe_buf, sem, acc_ref,               # scratch
                 *, tk, total_slots):
    b = pl.program_id(0)
    nb = pl.num_programs(0)
    g0 = offs_ref[b]
    g1 = offs_ref[b + 1]
    gtot = offs_ref[nb]
    seq_len = lens_ref[b]

    def copies(g):
        slot = g % NBUF
        bb = cb_ref[g]
        start = pl.multiple_of(cs_ref[g], tk)
        c1 = pltpu.make_async_copy(ckv_hbm.at[bb, pl.ds(start, tk), :], ckv_buf.at[slot], sem.at[0, slot])
        c2 = pltpu.make_async_copy(kpe_hbm.at[bb, pl.ds(start, tk), :], kpe_buf.at[slot], sem.at[1, slot])
        return c1, c2

    def start(g):
        c1, c2 = copies(g)
        c1.start()
        c2.start()

    def wait(g):
        c1, c2 = copies(g)
        c1.wait()
        c2.wait()

    # Prime the pipeline once, at the very first grid step.
    @pl.when(b == 0)
    def _():
        for d in range(NBUF - 1):
            @pl.when(d < gtot)
            def _():
                start(d)

    acc_ref[...] = jnp.zeros_like(acc_ref)
    qa = qa_ref[0]  # [128, 512] bf16, pre-scaled
    qp = qp_ref[0]  # [128, 64] bf16, pre-scaled

    def chunk(g, m, l, masked):
        wait(g)

        @pl.when(g + (NBUF - 1) < gtot)
        def _():
            start(g + (NBUF - 1))

        slot = g % NBUF
        ck = ckv_buf[slot]  # [tk, 512]
        kp = kpe_buf[slot]  # [tk, 64]
        nt = (((1,), (1,)), ((), ()))
        s = jax.lax.dot_general(qa, ck, nt, preferred_element_type=jnp.float32)
        s = s + jax.lax.dot_general(qp, kp, nt, preferred_element_type=jnp.float32)
        if masked:
            col = jax.lax.broadcasted_iota(jnp.int32, s.shape, 1) + (g - g0) * tk
            s = jnp.where(col < seq_len, s, -jnp.inf)
        m_new = jnp.maximum(m, jnp.max(s, axis=1, keepdims=True))
        alpha = jnp.exp(m - m_new)
        p = jnp.exp(s - m_new)
        l_new = alpha * l + jnp.sum(p, axis=1, keepdims=True)
        pv = jnp.dot(p.astype(jnp.bfloat16), ck, preferred_element_type=jnp.float32)
        acc_ref[...] = alpha * acc_ref[...] + pv
        return m_new, l_new

    m0 = jnp.full((qa.shape[0], 1), -jnp.inf, jnp.float32)
    l0 = jnp.zeros((qa.shape[0], 1), jnp.float32)
    m, l = jax.lax.fori_loop(g0, g1 - 1, lambda g, c: chunk(g, c[0], c[1], False), (m0, l0))
    m, l = chunk(g1 - 1, m, l, True)
    out_ref[0] = (acc_ref[...] / l).astype(out_ref.dtype)


def _attention(q_abs, q_pe, c_kv, k_pe, seq_lens):
    batch, heads, latent = q_abs.shape
    rope = q_pe.shape[2]
    capacity = c_kv.shape[1]
    tk = _pick_tk(capacity)
    nblk = capacity // tk
    gmax = batch * nblk

    lens = jnp.clip(seq_lens.astype(jnp.int32), 1, capacity)
    nchunks = (lens + tk - 1) // tk
    offs = jnp.concatenate([jnp.zeros((1,), jnp.int32), jnp.cumsum(nchunks).astype(jnp.int32)])
    g = jnp.arange(gmax, dtype=jnp.int32)
    cb = jnp.clip(jnp.searchsorted(offs, g, side="right") - 1, 0, batch - 1).astype(jnp.int32)
    cs = ((g - offs[cb]) * tk).astype(jnp.int32)
    cs = jnp.clip(cs, 0, capacity - tk)

    kernel = functools.partial(_attn_kernel, tk=tk, total_slots=gmax)
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=4,
        grid=(batch,),
        in_specs=[
            pl.BlockSpec((1, heads, latent), lambda b, *_: (b, 0, 0)),
            pl.BlockSpec((1, heads, rope), lambda b, *_: (b, 0, 0)),
            pl.BlockSpec(memory_space=pl.ANY),
            pl.BlockSpec(memory_space=pl.ANY),
        ],
        out_specs=pl.BlockSpec((1, heads, latent), lambda b, *_: (b, 0, 0)),
        scratch_shapes=[
            pltpu.VMEM((NBUF, tk, latent), c_kv.dtype),
            pltpu.VMEM((NBUF, tk, rope), k_pe.dtype),
            pltpu.SemaphoreType.DMA((2, NBUF)),
            pltpu.VMEM((heads, latent), jnp.float32),
        ],
    )
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        kernel,
        grid_spec=grid_spec,
        out_shape=jax.ShapeDtypeStruct((batch, heads, latent), jnp.bfloat16),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",),
                                             vmem_limit_bytes=48 * 1024 * 1024),
        **kwargs,
    )(lens, offs, cb, cs, q_abs, q_pe, c_kv, k_pe)


def run(q_nope, q_pe, w_uk, w_uv, c_kv, k_pe, seq_lens):
    q_abs = jnp.einsum("bhd,hdl->bhl", q_nope, w_uk, preferred_element_type=jnp.float32)
    q_abs = (q_abs * SCALE).astype(jnp.bfloat16)
    q_pe_s = (q_pe.astype(jnp.float32) * SCALE).astype(jnp.bfloat16)
    latent = _attention(q_abs, q_pe_s, c_kv, k_pe, seq_lens)
    out = jnp.einsum("bhl,hld->bhd", latent, w_uv, preferred_element_type=jnp.float32)
    return out.astype(jnp.bfloat16)

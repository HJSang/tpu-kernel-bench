"""Absorbed MLA decode: flash-decoding Pallas kernel with manual, length-aware cache DMA.

q_abs = q_nope @ w_uk (XLA), then one Pallas kernel streams only the valid cache rows of each request
(double-buffered manual DMA, prefetching across requests) with an online softmax, producing the
normalized latent [batch,128,512]; finally latent @ w_uv (XLA).
"""
import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

SCALE = float((1.0 + 0.1 * np.log(40.0)) ** 2 / np.sqrt(192.0))
NEG = -1e30


def _kernel(lens_ref, q_ref, qpe_ref, c_hbm, k_hbm, o_ref,
            cbuf, kbuf, sem, m_ref, l_ref, acc_ref, base_ref, *, tk, nb):
    b = pl.program_id(0)

    def copies(bb, j, slot):
        start = pl.multiple_of(j * tk, tk)
        cc = pltpu.make_async_copy(c_hbm.at[bb, pl.ds(start, tk), :], cbuf.at[slot], sem.at[0, slot])
        kc = pltpu.make_async_copy(k_hbm.at[bb, pl.ds(start, tk), :], kbuf.at[slot], sem.at[1, slot])
        return cc, kc

    def nchunks(bb):
        return jnp.maximum((lens_ref[bb] + tk - 1) // tk, 1)

    @pl.when(b == 0)
    def _():
        base_ref[0] = 0
        cc, kc = copies(0, 0, 0)
        cc.start()
        kc.start()

    length = lens_ref[b]
    n = nchunks(b)
    base = base_ref[0]

    m_ref[...] = jnp.full(m_ref.shape, NEG, jnp.float32)
    l_ref[...] = jnp.zeros(l_ref.shape, jnp.float32)
    acc_ref[...] = jnp.zeros(acc_ref.shape, jnp.float32)

    q = q_ref[0]
    qpe = qpe_ref[0]

    def body(j, carry):
        slot = (base + j) % 2
        nslot = 1 - slot

        @pl.when(j + 1 < n)
        def _():
            cc, kc = copies(b, j + 1, nslot)
            cc.start()
            kc.start()

        @pl.when(jnp.logical_and(j + 1 == n, b + 1 < nb))
        def _():
            cc, kc = copies(b + 1, 0, nslot)
            cc.start()
            kc.start()

        cc, kc = copies(b, j, slot)
        cc.wait()
        kc.wait()

        c = cbuf[slot]
        k = kbuf[slot]
        dn = (((1,), (1,)), ((), ()))
        s = jax.lax.dot_general(q, c, dn, preferred_element_type=jnp.float32)
        s = s + jax.lax.dot_general(qpe, k, dn, preferred_element_type=jnp.float32)
        s = s * SCALE
        col = j * tk + jax.lax.broadcasted_iota(jnp.int32, s.shape, 1)
        s = jnp.where(col < length, s, NEG)
        m_prev = m_ref[...]
        m_new = jnp.maximum(m_prev, jnp.max(s, axis=1, keepdims=True))
        alpha = jnp.exp(m_prev - m_new)
        p = jnp.exp(s - m_new)
        l_ref[...] = alpha * l_ref[...] + jnp.sum(p, axis=1, keepdims=True)
        acc_ref[...] = alpha * acc_ref[...] + jnp.dot(
            p.astype(jnp.bfloat16), c, preferred_element_type=jnp.float32)
        m_ref[...] = m_new
        return carry

    jax.lax.fori_loop(0, n, body, 0)
    base_ref[0] = base + n
    o_ref[0] = (acc_ref[...] / l_ref[...]).astype(o_ref.dtype)


def _attend(q_abs, q_pe, c_kv, k_pe, seq_lens):
    batch, heads, lat = q_abs.shape
    capacity = c_kv.shape[1]
    rope = k_pe.shape[2]
    tk = 512
    while capacity % tk:
        tk //= 2
    tk = min(tk, capacity)
    kernel = functools.partial(_kernel, tk=tk, nb=batch)
    extra = {}
    if jax.default_backend() != "tpu":
        extra["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((batch, heads, lat), jnp.bfloat16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(batch,),
            in_specs=[
                pl.BlockSpec((1, heads, lat), lambda b, lens: (b, 0, 0)),
                pl.BlockSpec((1, heads, rope), lambda b, lens: (b, 0, 0)),
                pl.BlockSpec(memory_space=pl.ANY),
                pl.BlockSpec(memory_space=pl.ANY),
            ],
            out_specs=pl.BlockSpec((1, heads, lat), lambda b, lens: (b, 0, 0)),
            scratch_shapes=[
                pltpu.VMEM((2, tk, lat), c_kv.dtype),
                pltpu.VMEM((2, tk, rope), k_pe.dtype),
                pltpu.SemaphoreType.DMA((2, 2)),
                pltpu.VMEM((heads, 1), jnp.float32),
                pltpu.VMEM((heads, 1), jnp.float32),
                pltpu.VMEM((heads, lat), jnp.float32),
                pltpu.SMEM((1,), jnp.int32),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=32 * 1024 * 1024),
        **extra,
    )(seq_lens.astype(jnp.int32), q_abs, q_pe, c_kv, k_pe)


def run(q_nope, q_pe, w_uk, w_uv, c_kv, k_pe, seq_lens):
    q_abs = jnp.einsum("bhd,hdl->bhl", q_nope, w_uk,
                       preferred_element_type=jnp.float32).astype(jnp.bfloat16)
    latent = _attend(q_abs, q_pe, c_kv, k_pe, seq_lens)
    out = jnp.einsum("bhl,hld->bhd", latent, w_uv, preferred_element_type=jnp.float32)
    return out.astype(jnp.bfloat16)

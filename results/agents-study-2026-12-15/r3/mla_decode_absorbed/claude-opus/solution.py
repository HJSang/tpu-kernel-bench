"""Absorbed MLA decode: XLA for the per-head weight projections, a Pallas flash-decode kernel over the
latent cache that only DMAs the valid prefix of each request (manual double-buffered DMA, prefetch runs
across request boundaries)."""
import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

SCALE = float((1.0 + 0.1 * np.log(40.0)) ** 2 / np.sqrt(192.0))
NEG = -1e30


def _kernel(lens_ref, q_ref, qpe_ref, c_hbm, k_hbm, o_ref, cbuf, kbuf, sem, slot_ref,
            m_ref, l_ref, acc_ref, *, tk, nb):
    b = pl.program_id(0)
    H = q_ref.shape[1]

    def copies(bb, blk, slot):
        start = pl.multiple_of(blk * tk, tk)
        cc = pltpu.make_async_copy(c_hbm.at[bb, pl.ds(start, tk)], cbuf.at[slot], sem.at[0, slot])
        kc = pltpu.make_async_copy(k_hbm.at[bb, pl.ds(start, tk)], kbuf.at[slot], sem.at[1, slot])
        return cc, kc

    @pl.when(b == 0)
    def _():
        slot_ref[0] = 0
        cc, kc = copies(0, 0, 0)
        cc.start()
        kc.start()

    length = lens_ref[b]
    nblk = (length + tk - 1) // tk

    m_ref[...] = jnp.full(m_ref.shape, NEG, jnp.float32)
    l_ref[...] = jnp.zeros(l_ref.shape, jnp.float32)
    acc_ref[...] = jnp.zeros(acc_ref.shape, jnp.float32)

    q = q_ref[0]
    qpe = qpe_ref[0]

    def body(i, carry):
        slot = slot_ref[0]
        other = 1 - slot
        cc, kc = copies(b, i, slot)
        cc.wait()
        kc.wait()

        @pl.when(i + 1 < nblk)
        def _():
            c2, k2 = copies(b, i + 1, other)
            c2.start()
            k2.start()

        @pl.when(jnp.logical_and(i + 1 >= nblk, b + 1 < nb))
        def _():
            c2, k2 = copies(b + 1, 0, other)
            c2.start()
            k2.start()

        c = cbuf[slot]
        kp = kbuf[slot]
        dn = (((1,), (1,)), ((), ()))
        s = lax.dot_general(q, c, dn, preferred_element_type=jnp.float32)
        s = s + lax.dot_general(qpe, kp, dn, preferred_element_type=jnp.float32)
        s = s * SCALE
        col = i * tk + lax.broadcasted_iota(jnp.int32, s.shape, 1)
        s = jnp.where(col < length, s, NEG)
        m_prev = m_ref[...]
        m_new = jnp.maximum(m_prev, jnp.max(s, axis=1, keepdims=True))
        alpha = jnp.exp(m_prev - m_new)
        p = jnp.exp(s - m_new)
        l_ref[...] = alpha * l_ref[...] + jnp.sum(p, axis=1, keepdims=True)
        acc_ref[...] = alpha * acc_ref[...] + jnp.dot(
            p.astype(jnp.bfloat16), c, preferred_element_type=jnp.float32)
        m_ref[...] = m_new
        slot_ref[0] = other
        return carry

    lax.fori_loop(0, nblk, body, 0)
    o_ref[0] = (acc_ref[...] * (1.0 / l_ref[...])).astype(o_ref.dtype)


def _attend(q_abs, q_pe, c_kv, k_pe, seq_lens):
    B, H, L = q_abs.shape
    R = q_pe.shape[2]
    cap = c_kv.shape[1]
    tk = min(512, cap)
    while cap % tk:
        tk //= 2
    kern = functools.partial(_kernel, tk=tk, nb=B)
    interpret = pltpu.InterpretParams() if jax.default_backend() != "tpu" else False
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1,
        grid=(B,),
        in_specs=[
            pl.BlockSpec((1, H, L), lambda b, lens: (b, 0, 0)),
            pl.BlockSpec((1, H, R), lambda b, lens: (b, 0, 0)),
            pl.BlockSpec(memory_space=pl.ANY),
            pl.BlockSpec(memory_space=pl.ANY),
        ],
        out_specs=pl.BlockSpec((1, H, L), lambda b, lens: (b, 0, 0)),
        scratch_shapes=[
            pltpu.VMEM((2, tk, L), c_kv.dtype),
            pltpu.VMEM((2, tk, R), k_pe.dtype),
            pltpu.SemaphoreType.DMA((2, 2)),
            pltpu.SMEM((1,), jnp.int32),
            pltpu.VMEM((H, 1), jnp.float32),
            pltpu.VMEM((H, 1), jnp.float32),
            pltpu.VMEM((H, L), jnp.float32),
        ],
    )
    return pl.pallas_call(
        kern,
        grid_spec=grid_spec,
        out_shape=jax.ShapeDtypeStruct((B, H, L), jnp.bfloat16),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=48 * 1024 * 1024,
        ),
        interpret=interpret,
    )(seq_lens, q_abs, q_pe, c_kv, k_pe)


def run(q_nope, q_pe, w_uk, w_uv, c_kv, k_pe, seq_lens):
    q_abs = jnp.einsum("bhd,hdl->bhl", q_nope, w_uk,
                       preferred_element_type=jnp.float32).astype(jnp.bfloat16)
    latent = _attend(q_abs, q_pe, c_kv, k_pe, seq_lens.astype(jnp.int32))
    out = jnp.einsum("bhl,hld->bhd", latent, w_uv, preferred_element_type=jnp.float32)
    return out.astype(jnp.bfloat16)

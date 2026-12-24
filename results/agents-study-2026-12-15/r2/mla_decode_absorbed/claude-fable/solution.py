"""Absorbed MLA decode: one fused single-pass Pallas kernel (online softmax) over the latent cache.

The cache is read from HBM once per request; logits, softmax and the weighted latent sum are
computed in VMEM in 1024-slot sub-chunks, and sub-chunks past seq_lens[b] are skipped.
"""
import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

SCALE = (1.0 + 0.1 * np.log(40.0)) ** 2 / np.sqrt(192.0)

SUB = 1024  # slots per in-kernel sub-chunk
LANES = 128
MASK_VALUE = -0.7 * float(np.finfo(np.float32).max)
TRANS_B = (((1,), (1,)), ((), ()))


def es(spec, a, b):
    return jnp.einsum(spec, a, b, preferred_element_type=jnp.float32)


def _baseline(q_nope, q_pe, w_uk, w_uv, c_kv, k_pe, seq_lens):
    capacity = c_kv.shape[1]
    q_abs = es("bhd,hdl->bhl", q_nope, w_uk)
    logits = es("bhl,bcl->bhc", q_abs, c_kv) + es("bhr,bcr->bhc", q_pe, k_pe)
    visible = jnp.arange(capacity)[None, :] < seq_lens[:, None]
    logits = jnp.where(visible[:, None, :], SCALE * logits, jnp.finfo(jnp.float32).min)
    probabilities = jax.nn.softmax(logits, axis=-1).astype(jnp.bfloat16)
    latent = es("bhc,bcl->bhl", probabilities, c_kv)
    return es("bhl,hld->bhd", latent, w_uv).astype(jnp.bfloat16)


def _kernel(lens_ref, qa_ref, qp_ref, c_ref, k_ref, o_ref, m_ref, l_ref, acc_ref, *, n_sub):
    heads, latent = acc_ref.shape
    n = lens_ref[pl.program_id(0)]

    m_ref[...] = jnp.full(m_ref.shape, -jnp.inf, jnp.float32)
    l_ref[...] = jnp.zeros(l_ref.shape, jnp.float32)
    acc_ref[...] = jnp.zeros(acc_ref.shape, jnp.float32)

    def chunk(t, masked):
        lo = t * SUB
        qa = qa_ref[0]  # [heads, latent], already scaled
        qp = qp_ref[0]  # [heads, rope], already scaled
        c = c_ref[0, lo:lo + SUB, :]  # [SUB, latent]
        k = k_ref[0, lo:lo + SUB, :]  # [SUB, rope]
        s = jax.lax.dot_general(qa, c, TRANS_B, preferred_element_type=jnp.float32)
        s = s + jax.lax.dot_general(qp, k, TRANS_B, preferred_element_type=jnp.float32)
        if masked:
            col = jax.lax.broadcasted_iota(jnp.int32, (heads, SUB), 1)
            s = jnp.where(col < n - lo, s, MASK_VALUE)
        m_prev = m_ref[...]  # [heads, 128]
        l_prev = l_ref[...]
        m_curr = jnp.max(s, axis=1)[:, None]  # [heads, 1]
        m_next = jnp.maximum(m_prev, m_curr)  # [heads, 128]
        p = jnp.exp(s - jnp.tile(m_next, (1, SUB // LANES)))
        alpha = jnp.exp(m_prev - m_next)  # [heads, 128]
        l_ref[...] = alpha * l_prev + jnp.sum(p, axis=1)[:, None]
        m_ref[...] = m_next
        pv = jax.lax.dot_general(p.astype(c.dtype), c, (((1,), (0,)), ((), ())),
                                 preferred_element_type=jnp.float32)  # [heads, latent]
        acc_ref[...] = acc_ref[...] * jnp.tile(alpha, (1, latent // LANES)) + pv

    for t in range(n_sub):
        lo = t * SUB
        # Fully valid sub-chunk: no mask needed.
        pl.when(n >= lo + SUB)(functools.partial(chunk, t, False))
        # The sub-chunk holding the end of the sequence: mask the poisoned tail.
        pl.when(jnp.logical_and(n > lo, n < lo + SUB))(functools.partial(chunk, t, True))

    inv_l = 1.0 / l_ref[...]
    o_ref[0] = (acc_ref[...] * jnp.tile(inv_l, (1, latent // LANES))).astype(o_ref.dtype)


def _fused(q_nope, q_pe, w_uk, w_uv, c_kv, k_pe, seq_lens):
    batch, capacity, latent = c_kv.shape
    heads = q_nope.shape[1]
    rope = q_pe.shape[2]
    # The softmax scale is folded into the (tiny) query side.
    qa = (es("bhd,hdl->bhl", q_nope, w_uk) * np.float32(SCALE)).astype(jnp.bfloat16)
    qp = (q_pe.astype(jnp.float32) * np.float32(SCALE)).astype(jnp.bfloat16)

    def per_request(b, lens):
        return (b, 0, 0)

    interpret = False if jax.default_backend() == "tpu" else pltpu.InterpretParams()
    weighted = pl.pallas_call(
        functools.partial(_kernel, n_sub=capacity // SUB),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(batch,),
            in_specs=[
                pl.BlockSpec((1, heads, latent), per_request),
                pl.BlockSpec((1, heads, rope), per_request),
                pl.BlockSpec((1, capacity, latent), per_request),
                pl.BlockSpec((1, capacity, rope), per_request),
            ],
            out_specs=pl.BlockSpec((1, heads, latent), per_request),
            scratch_shapes=[
                pltpu.VMEM((heads, LANES), jnp.float32),
                pltpu.VMEM((heads, LANES), jnp.float32),
                pltpu.VMEM((heads, latent), jnp.float32),
            ],
        ),
        out_shape=jax.ShapeDtypeStruct((batch, heads, latent), jnp.bfloat16),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=48 * 1024 * 1024,
        ),
        interpret=interpret,
    )(seq_lens.astype(jnp.int32), qa, qp, c_kv, k_pe)
    return es("bhl,hld->bhd", weighted, w_uv).astype(jnp.bfloat16)


def run(q_nope, q_pe, w_uk, w_uv, c_kv, k_pe, seq_lens):
    capacity, latent = c_kv.shape[1], c_kv.shape[2]
    heads = q_nope.shape[1]
    fused_ok = (
        capacity % SUB == 0
        and capacity <= 8 * SUB
        and latent % LANES == 0
        and heads % 8 == 0
        and c_kv.dtype == jnp.bfloat16
        and k_pe.dtype == jnp.bfloat16
    )
    if not fused_ok:
        return _baseline(q_nope, q_pe, w_uk, w_uv, c_kv, k_pe, seq_lens)
    return _fused(q_nope, q_pe, w_uk, w_uv, c_kv, k_pe, seq_lens)

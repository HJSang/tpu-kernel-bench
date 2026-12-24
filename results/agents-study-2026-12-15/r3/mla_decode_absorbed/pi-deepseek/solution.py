"""Absorbed MLA decode: fused Pallas/TPU flash-decode kernel.

Pipeline (per call):
  1. q_abs = q_nope @ w_uk                (plain JAX bf16 matmul, f32 accumulate)
  2. one Pallas kernel program per request that streams the cache in blocks of 512 slots
     with double-buffered DMA, keeps the online-softmax state ([128, 512] f32 accumulator)
     in VMEM, and iterates only over the blocks that hold valid slots (dynamic trip count),
     so unused poisoned slots are never read.
  3. out = latent @ w_uv                  (plain JAX bf16 matmul, f32 accumulate)
"""
import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

LOG2E = 1.4426950408889634
SCALE = (1.0 + 0.1 * np.log(40.0)) ** 2 / np.sqrt(192.0) * LOG2E
NEG = -0.7 * float(np.finfo(np.float32).max)
TRANS = (((1,), (1,)), ((), ()))  # contract the trailing axis of both operands
HEADS = 128
LATENT = 512
ROPE = 64


def _kernel(BC, C):
    def kernel(lens_ref, qa_ref, qp_ref, c_ref, kp_ref, lat_ref,
               c_buf, kp_buf, sems):
        b = pl.program_id(0)
        length = lens_ref[b]
        nblk = lax.div(length + (BC - 1), BC)
        qa = qa_ref[...]  # [HEADS, LATENT] bf16
        qp = qp_ref[...]  # [HEADS, ROPE] bf16
        row0 = b * C

        def load(k, buf):
            row = row0 + k * BC
            idx = pl.dslice(row, BC)
            pltpu.make_async_copy(
                c_ref.at[idx, :], c_buf.at[buf], sems.at[buf]).start()
            pltpu.make_async_copy(
                kp_ref.at[idx, :], kp_buf.at[buf], sems.at[buf]).start()

        def wait(buf):
            pltpu.make_async_copy(
                c_buf.at[buf], c_buf.at[buf], sems.at[buf]).wait()
            pltpu.make_async_copy(
                kp_buf.at[buf], kp_buf.at[buf], sems.at[buf]).wait()

        load(0, 0)

        def body(k, carry):
            m_i, l_i, acc, buf = carry
            nxt = 1 - buf
            nk = jnp.minimum(k + 1, nblk - 1)

            @pl.when(k + 1 < nblk)
            def prefetch():
                load(nk, nxt)

            wait(buf)
            c = c_buf.at[buf][...]  # [BC, LATENT] bf16
            kp = kp_buf.at[buf][...]  # [BC, ROPE] bf16
            s = lax.dot_general(qa, c, TRANS, preferred_element_type=jnp.float32)
            s += lax.dot_general(qp, kp, TRANS, preferred_element_type=jnp.float32)
            s *= SCALE
            cols = jnp.arange(BC, dtype=jnp.int32) + k * BC
            s = jnp.where(cols[None, :] < length, s, NEG)
            m_new = jnp.maximum(m_i, jnp.max(s, axis=1))
            p = jnp.exp2(s - m_new[:, None])
            alpha = jnp.exp2(m_i - m_new)
            l_i = l_i * alpha + jnp.sum(p, axis=1)
            acc = acc * alpha[:, None] + lax.dot(
                p.astype(jnp.bfloat16), c, preferred_element_type=jnp.float32
            )
            return (m_new, l_i, acc, nxt)

        m_i = jnp.full((HEADS,), -jnp.inf, jnp.float32)
        l_i = jnp.zeros((HEADS,), jnp.float32)
        acc = jnp.zeros((HEADS, LATENT), jnp.float32)
        _, l_i, acc, _ = lax.fori_loop(
            0, nblk, body, (m_i, l_i, acc, jnp.int32(0))
        )
        lat_ref[0] = (acc * (1.0 / l_i)[:, None]).astype(jnp.bfloat16)

    return kernel


def _attn(qa, qp, c_kv, k_pe, seq_lens):
    B, C, _ = c_kv.shape
    BC = 512 if C >= 512 else C
    c2 = c_kv.reshape(B * C, LATENT)
    kp2 = k_pe.reshape(B * C, ROPE)
    qa2 = qa.reshape(B * HEADS, LATENT)
    qp2 = qp.reshape(B * HEADS, ROPE)

    def q_index(b, *_):
        return (b, 0)

    def lat_index(b, *_):
        return (b, 0, 0)

    spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1,
        in_specs=[
            pl.BlockSpec((HEADS, LATENT), q_index),
            pl.BlockSpec((HEADS, ROPE), q_index),
            pl.BlockSpec(memory_space=pl.ANY),
            pl.BlockSpec(memory_space=pl.ANY),
        ],
        out_specs=[pl.BlockSpec((1, HEADS, LATENT), lat_index)],
        grid=(B,),
        scratch_shapes=[
            pltpu.VMEM((2, BC, LATENT), jnp.bfloat16),
            pltpu.VMEM((2, BC, ROPE), jnp.bfloat16),
            pltpu.SemaphoreType.DMA((2,)),
        ],
    )
    (lat,) = pl.pallas_call(
        _kernel(BC, C),
        grid_spec=spec,
        out_shape=[jax.ShapeDtypeStruct((B, HEADS, LATENT), jnp.bfloat16)],
        interpret=None if jax.default_backend() == "tpu" else pltpu.InterpretParams(),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=32 * 1024 * 1024,
        ),
    )(seq_lens, qa2, qp2, c2, kp2)
    return lat


def run(q_nope, q_pe, w_uk, w_uv, c_kv, k_pe, seq_lens):
    qa = jnp.einsum(
        "bhd,hdl->bhl", q_nope, w_uk, preferred_element_type=jnp.float32
    ).astype(jnp.bfloat16)
    lat = _attn(qa, q_pe, c_kv, k_pe, seq_lens)
    return jnp.einsum(
        "bhl,hld->bhd", lat, w_uv, preferred_element_type=jnp.float32
    ).astype(jnp.bfloat16)

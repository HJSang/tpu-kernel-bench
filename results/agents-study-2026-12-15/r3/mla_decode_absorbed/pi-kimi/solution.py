import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_SCALE = (1.0 + 0.1 * np.log(40.0)) ** 2 / np.sqrt(192.0)
_BLOCK_C = 512


def _flash_kernel(q_ref, qr_ref, c_ref, kr_ref, lengths_ref, out_ref,
                  m_ref, l_ref, acc_ref, c_buf, kr_buf, c_sem, kr_sem):
    b = pl.program_id(0)
    block_c = min(_BLOCK_C, c_ref.shape[1])
    q = q_ref[0]
    qr = qr_ref[0]
    length = lengths_ref[b]
    m_ref[...] = jnp.full((128, 1), -jnp.inf, jnp.float32)
    l_ref[...] = jnp.zeros((128, 1), jnp.float32)
    acc_ref[...] = jnp.zeros((128, 512), jnp.float32)

    def start_copy(i, buf):
        start = i * block_c
        pltpu.make_async_copy(
            c_ref.at[b, pl.dslice(start, block_c), :], c_buf.at[buf],
            c_sem.at[buf]).start()
        pltpu.make_async_copy(
            kr_ref.at[b, pl.dslice(start, block_c), :], kr_buf.at[buf],
            kr_sem.at[buf]).start()

    def block(i, masked):
        start = i * block_c
        buf = i % 2
        pltpu.make_async_copy(c_buf.at[buf], c_buf.at[buf],
                              c_sem.at[buf]).wait()
        pltpu.make_async_copy(kr_buf.at[buf], kr_buf.at[buf],
                              kr_sem.at[buf]).wait()
        c = c_buf[buf]
        kr = kr_buf[buf]
        scores = jax.lax.dot(q, c.T, preferred_element_type=jnp.float32)
        scores += jax.lax.dot(qr, kr.T, preferred_element_type=jnp.float32)
        scores *= _SCALE
        if masked:
            cols = start + jax.lax.broadcasted_iota(
                jnp.int32, scores.shape, 1)
            scores = jnp.where(cols < length, scores, -jnp.inf)
        m_old = m_ref[...]
        m_new = jnp.maximum(m_old, jnp.max(scores, axis=1)[:, None])
        p = jnp.exp(scores - m_new)
        alpha = jnp.exp(m_old - m_new)
        l_ref[...] = l_ref[...] * alpha + jnp.sum(p, axis=1)[:, None]
        acc_ref[...] = acc_ref[...] * alpha + jax.lax.dot(
            p.astype(jnp.bfloat16), c, preferred_element_type=jnp.float32)
        m_ref[...] = m_new

    n_full = length // block_c
    has_tail = n_full * block_c < length
    n_blocks = n_full + has_tail.astype(jnp.int32)
    start_copy(0, 0)

    def full_body(i, _):
        @pl.when(i + 1 < n_blocks)
        def prefetch():
            start_copy(i + 1, (i + 1) % 2)
        block(i, False)
        return ()

    jax.lax.fori_loop(0, n_full, full_body, ())

    @pl.when(has_tail)
    def tail():
        block(n_full, True)

    out_ref[0] = (acc_ref[...] / l_ref[...]).astype(out_ref.dtype)


def _attention(q, qr, c, kr, lengths):
    batch = q.shape[0]
    block_c = min(_BLOCK_C, c.shape[1])
    return pl.pallas_call(
        _flash_kernel,
        out_shape=jax.ShapeDtypeStruct(q.shape, jnp.bfloat16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(batch,),
            in_specs=[
                pl.BlockSpec((1, 128, 512), lambda b: (b, 0, 0)),
                pl.BlockSpec((1, 128, 64), lambda b: (b, 0, 0)),
                pl.BlockSpec(),
                pl.BlockSpec(),
                pl.BlockSpec(),
            ],
            out_specs=pl.BlockSpec((1, 128, 512), lambda b: (b, 0, 0)),
            scratch_shapes=[
                pltpu.VMEM((128, 1), jnp.float32),
                pltpu.VMEM((128, 1), jnp.float32),
                pltpu.VMEM((128, 512), jnp.float32),
                pltpu.VMEM((2, block_c, 512), jnp.bfloat16),
                pltpu.VMEM((2, block_c, 64), jnp.bfloat16),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((2,)),
            ],
        ),
        interpret=(pltpu.InterpretParams()
                   if jax.default_backend() != "tpu" else False),
        name="mla_flash_decode",
    )(q, qr, c, kr, lengths)


def run(q_nope, q_pe, w_uk, w_uv, c_kv, k_pe, seq_lens):
    q_abs = jnp.einsum("bhd,hdl->bhl", q_nope, w_uk,
                       preferred_element_type=jnp.float32)
    latent = _attention(q_abs.astype(jnp.bfloat16), q_pe, c_kv, k_pe,
                        seq_lens)
    return jnp.einsum("bhl,hld->bhd", latent, w_uv,
                      preferred_element_type=jnp.float32).astype(jnp.bfloat16)

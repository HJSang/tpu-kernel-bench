"""DeepSeek-V3 absorbed MLA decode: one fused single-pass Pallas kernel over the latent cache.

The cache (c_kv, k_pe) is streamed through VMEM once in chunks of CHUNK slots; each chunk does the
logits matmul, an online (running max) softmax and the probability-weighted latent matmul while the
chunk is resident, so the cache is read from HBM once instead of twice and the [batch, heads, capacity]
logits never touch HBM. Chunks that lie wholly beyond seq_lens[b] (poison, never to be read per the
contract) are neither fetched (their block index is clamped to the last valid chunk) nor computed.
"""
import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

SCALE = (1.0 + 0.1 * np.log(40.0)) ** 2 / np.sqrt(192.0)
CHUNK = 2048  # cache slots per grid step (2 MiB of c_kv)
NEG = -1e30
LANES = 128


def es(spec, a, b):
    return jnp.einsum(spec, a, b, preferred_element_type=jnp.float32)


def _widen(x, width):
    """[rows, 128] lane-replicated state -> [rows, width]."""
    if width == LANES:
        return x
    if width % LANES == 0:
        return jnp.tile(x, (1, width // LANES))
    if width < LANES:
        return x[:, :width]
    raise NotImplementedError(f"width {width} is neither below nor a multiple of {LANES}")


def _kernel(lens_ref, blk_ref, qa_ref, qp_ref, c_ref, k_ref, o_ref, m_ref, l_ref, acc_ref, *, chunk, n_chunks):
    b = pl.program_id(0)
    j = pl.program_id(1)
    length = lens_ref[b]
    start = j * chunk
    heads, latent = acc_ref.shape

    @pl.when(j == 0)
    def _init():
        m_ref[...] = jnp.full(m_ref.shape, -jnp.inf, jnp.float32)
        l_ref[...] = jnp.zeros(l_ref.shape, jnp.float32)
        acc_ref[...] = jnp.zeros(acc_ref.shape, jnp.float32)

    @pl.when(start < length)
    def _chunk():
        c = c_ref[0]  # [chunk, 512] bf16
        contract_last = (((1,), (1,)), ((), ()))
        s = jax.lax.dot_general(qa_ref[0], c, contract_last, preferred_element_type=jnp.float32)
        s += jax.lax.dot_general(qp_ref[0], k_ref[0], contract_last, preferred_element_type=jnp.float32)
        col = jax.lax.broadcasted_iota(jnp.int32, (heads, chunk), 1)
        s = s + jnp.where(col < length - start, 0.0, NEG)  # [heads, chunk], already scaled through q
        m_prev = m_ref[...]  # [heads, 128], every lane the same
        m_curr = jnp.max(s, axis=1)[:, None]  # [heads, 1]
        m_next = jnp.maximum(m_prev, m_curr)  # [heads, 128]
        e = jnp.exp(s - _widen(m_next, chunk))  # [heads, chunk]
        alpha = jnp.exp(m_prev - m_next)  # [heads, 128]
        l_ref[...] = alpha * l_ref[...] + jnp.sum(e, axis=1)[:, None]
        pv = jax.lax.dot(e.astype(c.dtype), c, preferred_element_type=jnp.float32)  # [heads, 512]
        acc_ref[...] = acc_ref[...] * _widen(alpha, latent) + pv
        m_ref[...] = m_next

    @pl.when(j == n_chunks - 1)
    def _finish():
        o_ref[0] = (acc_ref[...] / _widen(l_ref[...], latent)).astype(o_ref.dtype)


def _attend(qa, qp, c_kv, k_pe, seq_lens):
    batch, capacity, latent = c_kv.shape
    heads = qa.shape[1]
    rope = k_pe.shape[2]
    chunk = CHUNK if (capacity > CHUNK and capacity % CHUNK == 0) else capacity
    n_chunks = capacity // chunk

    lens = seq_lens.astype(jnp.int32)
    # Block index of every grid step: chunks past the valid length re-use the last valid chunk, so they
    # are not fetched again (and the kernel skips their compute).
    last = jnp.maximum(lens - 1, 0) // chunk
    blk = jnp.minimum(jnp.arange(n_chunks, dtype=jnp.int32)[None, :], last[:, None]).astype(jnp.int32)

    def per_request(b, j, lens_ref, blk_ref):
        return (b, 0, 0)

    def per_chunk(b, j, lens_ref, blk_ref):
        return (b, blk_ref[b, j], 0)

    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        functools.partial(_kernel, chunk=chunk, n_chunks=n_chunks),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(batch, n_chunks),
            in_specs=[
                pl.BlockSpec((1, heads, latent), per_request),
                pl.BlockSpec((1, heads, rope), per_request),
                pl.BlockSpec((1, chunk, latent), per_chunk),
                pl.BlockSpec((1, chunk, rope), per_chunk),
            ],
            out_specs=pl.BlockSpec((1, heads, latent), per_request),
            scratch_shapes=[
                pltpu.VMEM((heads, LANES), jnp.float32),
                pltpu.VMEM((heads, LANES), jnp.float32),
                pltpu.VMEM((heads, latent), jnp.float32),
            ],
        ),
        out_shape=jax.ShapeDtypeStruct((batch, heads, latent), jnp.bfloat16),
        **kwargs,
    )(lens, blk, qa, qp, c_kv, k_pe)


def run(q_nope, q_pe, w_uk, w_uv, c_kv, k_pe, seq_lens):
    capacity = c_kv.shape[1]
    q_abs = es("bhd,hdl->bhl", q_nope, w_uk)
    if capacity % LANES:
        # Small odd capacities (correctness-only shapes): the plain XLA path.
        logits = es("bhl,bcl->bhc", q_abs, c_kv) + es("bhr,bcr->bhc", q_pe, k_pe)
        visible = jnp.arange(capacity)[None, :] < seq_lens[:, None]
        logits = jnp.where(visible[:, None, :], SCALE * logits, jnp.finfo(jnp.float32).min)
        probabilities = jax.nn.softmax(logits, axis=-1).astype(jnp.bfloat16)
        latent = es("bhc,bcl->bhl", probabilities, c_kv)
        return es("bhl,hld->bhd", latent, w_uv).astype(jnp.bfloat16)
    # The softmax scale is folded into the (tiny) query side, before the bf16 rounding of q_abs.
    qa = (SCALE * q_abs).astype(jnp.bfloat16)
    qp = (SCALE * q_pe.astype(jnp.float32)).astype(jnp.bfloat16)
    latent = _attend(qa, qp, c_kv, k_pe, seq_lens)  # bf16 [batch, heads, 512]
    return es("bhl,hld->bhd", latent, w_uv).astype(jnp.bfloat16)

"""Absorbed MLA decode: one fused, length-aware Pallas pass over the latent cache.

The baseline reads the whole cache twice (logits, then P@C) and materialises [B,128,C] logits in HBM.
Here a Pallas kernel walks each request's cache in blocks, reads every block once, keeps the scores in
VMEM (online softmax, flash-attention style), does not fetch blocks that lie entirely past seq_lens[b],
and computes only the valid 256-slot chunks of each block. The two small per-head weight contractions
stay in XLA, as in the baseline. Capacities that are not a multiple of 1024 take the plain-JAX path.
"""
import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

SCALE = (1.0 + 0.1 * np.log(40.0)) ** 2 / np.sqrt(192.0)
NEG = -1e30  # finite mask value: exp(NEG - m) == 0 and no inf - inf


def es(spec, a, b):
    return jnp.einsum(spec, a, b, preferred_element_type=jnp.float32)


LANES = 128


def _block_slots(capacity):
    """(slots per fetched cache block, slots per compute chunk) from the capacity alone, or None for the
    plain-XLA path (small or odd capacities, where the kernel's shapes would not be whole lane tiles)."""
    if capacity % 1024:
        return None
    return 1024, 256


def _widen(x, width):
    """[rows, LANES] per-row state repeated along lanes to [rows, width]."""
    reps = width // x.shape[1]
    return x if reps == 1 else jnp.concatenate([x] * reps, axis=1)


def _kernel(lens_ref, q_ref, qpe_ref, c_ref, kpe_ref, o_ref, m_ref, l_ref, acc_ref, *, slots, chunk, nblk):
    b = pl.program_id(0)
    j = pl.program_id(1)
    length = lens_ref[b]
    start = j * slots
    # Valid slots of this block, rounded up to whole chunks (0: the block is entirely past the length).
    n_chunks = (jnp.clip(length - start, 0, slots) + (chunk - 1)) // chunk
    width = acc_ref.shape[1]

    @pl.when(j == 0)
    def _init():
        m_ref[...] = jnp.full(m_ref.shape, NEG, jnp.float32)
        l_ref[...] = jnp.zeros(l_ref.shape, jnp.float32)
        acc_ref[...] = jnp.zeros(acc_ref.shape, jnp.float32)

    def update(n):
        """Online-softmax update with the first n (static) slots of the block."""
        c = c_ref[0, :n, :]  # [n, 512] bf16
        # q is pre-scaled, so s is the scaled logit block [128 heads, n], accumulated in f32.
        s = jnp.einsum("nd,md->nm", q_ref[0], c, preferred_element_type=jnp.float32)
        s = s + jnp.einsum("nd,md->nm", qpe_ref[0], kpe_ref[0, :n, :], preferred_element_type=jnp.float32)
        col = start + jax.lax.broadcasted_iota(jnp.int32, s.shape, 1)
        s = jnp.where(col < length, s, NEG)  # poisoned slots never contribute; slot `start` is valid
        m_curr = jnp.max(s, axis=1, keepdims=True)  # [128, 1], finite
        p = jnp.exp(s - m_curr)
        pv = jnp.dot(p.astype(jnp.bfloat16), c, preferred_element_type=jnp.float32)  # [128, 512]
        l_curr = jnp.broadcast_to(jnp.sum(p, axis=1, keepdims=True), m_ref.shape)
        m_curr = jnp.broadcast_to(m_curr, m_ref.shape)
        m_prev = m_ref[...]  # [128, LANES]
        m_next = jnp.maximum(m_prev, m_curr)
        alpha = jnp.exp(m_prev - m_next)
        beta = jnp.exp(m_curr - m_next)
        m_ref[...] = m_next
        l_ref[...] = alpha * l_ref[...] + beta * l_curr
        acc_ref[...] = _widen(alpha, width) * acc_ref[...] + _widen(beta, width) * pv

    # One statically shaped variant per number of chunks; exactly one (or none) runs per step, so the
    # partly valid last block of a request costs only its valid chunks.
    for k in range(1, slots // chunk + 1):
        pl.when(n_chunks == k)(functools.partial(update, k * chunk))

    @pl.when(j == nblk - 1)
    def _finish():
        l = l_ref[...]
        l = jnp.where(l == 0.0, 1.0, l)
        o_ref[0] = (acc_ref[...] / _widen(l, width)).astype(o_ref.dtype)


def _attend(q, qpe, c_kv, k_pe, seq_lens, slots, chunk):
    """latent[b,h] = softmax(q[b,h]@c_kv[b].T + qpe[b,h]@k_pe[b].T over valid slots) @ c_kv[b], as bf16."""
    batch, capacity, latent = c_kv.shape
    heads = q.shape[1]
    rope = k_pe.shape[2]
    nblk = capacity // slots

    def cache_block(b, j, lens):
        # Steps past the last valid block keep its index: nothing new is fetched for them.
        last = jnp.maximum(lens[b] - 1, 0) // slots
        return b, jnp.minimum(j, last), 0

    def per_request(b, j, lens):
        return b, 0, 0

    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1,
        grid=(batch, nblk),
        in_specs=[
            pl.BlockSpec((1, heads, latent), per_request),
            pl.BlockSpec((1, heads, rope), per_request),
            pl.BlockSpec((1, slots, latent), cache_block),
            pl.BlockSpec((1, slots, rope), cache_block),
        ],
        out_specs=pl.BlockSpec((1, heads, latent), per_request),
        scratch_shapes=[
            pltpu.VMEM((heads, LANES), jnp.float32),
            pltpu.VMEM((heads, LANES), jnp.float32),
            pltpu.VMEM((heads, latent), jnp.float32),
        ],
    )
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        functools.partial(_kernel, slots=slots, chunk=chunk, nblk=nblk),
        grid_spec=grid_spec,
        out_shape=jax.ShapeDtypeStruct((batch, heads, latent), jnp.bfloat16),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary", "arbitrary")),
        **kwargs,
    )(seq_lens.astype(jnp.int32), q, qpe, c_kv, k_pe)


def _baseline(q_nope, q_pe, w_uk, w_uv, c_kv, k_pe, seq_lens):
    """The plain-JAX path, kept for capacities the kernel is not built for."""
    capacity = c_kv.shape[1]
    q_abs = es("bhd,hdl->bhl", q_nope, w_uk)
    logits = es("bhl,bcl->bhc", q_abs, c_kv) + es("bhr,bcr->bhc", q_pe, k_pe)
    visible = jnp.arange(capacity)[None, :] < seq_lens[:, None]
    logits = jnp.where(visible[:, None, :], SCALE * logits, jnp.finfo(jnp.float32).min)
    probabilities = jax.nn.softmax(logits, axis=-1).astype(jnp.bfloat16)
    latent = es("bhc,bcl->bhl", probabilities, c_kv)
    return es("bhl,hld->bhd", latent, w_uv).astype(jnp.bfloat16)


def _fused(q_nope, q_pe, w_uk, w_uv, c_kv, k_pe, seq_lens, slots, chunk):
    q_abs = (SCALE * es("bhd,hdl->bhl", q_nope, w_uk)).astype(jnp.bfloat16)
    q_rope = (SCALE * q_pe.astype(jnp.float32)).astype(jnp.bfloat16)
    latent = _attend(q_abs, q_rope, c_kv, k_pe, seq_lens, slots, chunk)
    return es("bhl,hld->bhd", latent, w_uv).astype(jnp.bfloat16)


def run(q_nope, q_pe, w_uk, w_uv, c_kv, k_pe, seq_lens):
    plan = _block_slots(c_kv.shape[1])
    if plan is None:
        return _baseline(q_nope, q_pe, w_uk, w_uv, c_kv, k_pe, seq_lens)
    return _fused(q_nope, q_pe, w_uk, w_uv, c_kv, k_pe, seq_lens, *plan)

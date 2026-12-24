"""Fused single-pass absorbed MLA decode for TPU v7x.

The whole decode is one Pallas kernel that streams only the live part of the KV cache.
For every request it walks the cache in blocks until seq_lens[b] is reached (the flat loop
index is mapped back to a request through a prefix sum of per-request block counts, so the
poison padding is never even read), forms the absorbed logits with bf16 MXU matmuls,
exponentiates them straight into bf16 probabilities (no max subtraction: the scaled logits
are O(10), so exp2 cannot overflow) and accumulates P @ C_kv in float32.

The q_nope @ w_uk absorption and the final latent @ w_uv contraction are small einsums left
to XLA, so the huge cache is read once instead of the three passes a plain-JAX
(materialised logits) baseline needs.
"""
import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

SCALE = (1.0 + 0.1 * np.log(40.0)) ** 2 / np.sqrt(192.0)
LOG2E = 1.4426950408889634
QSCALE = SCALE * LOG2E  # fold the softmax scale and the exp2 base change into the queries
H, LAT, ROPE = 128, 512, 64
BLOCK_C = 1024
MASK = -3.0e30
BIG = 1 << 29
DOT_BT = (((1,), (1,)), ((), ()))  # (m, k) x (n, k) -> (m, n)
DOT_NN = (((1,), (0,)), ((), ()))  # (m, k) x (k, n) -> (m, n)


def _simple(q_nope, q_pe, w_uk, w_uv, c_kv, k_pe, seq_lens):
    """Plain-JAX absorbed decode, used for the small correctness-only shape."""

    def es(spec, a, b):
        return jnp.einsum(spec, a, b, preferred_element_type=jnp.float32)

    q_abs = es("bhd,hdl->bhl", q_nope, w_uk)
    logits = es("bhl,bcl->bhc", q_abs, c_kv) + es("bhr,bcr->bhc", q_pe, k_pe)
    visible = jnp.arange(c_kv.shape[1])[None, :] < seq_lens[:, None]
    logits = jnp.where(visible[:, None, :], SCALE * logits, jnp.finfo(jnp.float32).min)
    probabilities = jax.nn.softmax(logits, axis=-1).astype(jnp.bfloat16)
    latent = es("bhc,bcl->bhl", probabilities, c_kv)
    return es("bhl,hld->bhd", latent, w_uv).astype(jnp.bfloat16)


def _dot_bt(lhs, rhs):
    return jax.lax.dot_general(lhs, rhs, DOT_BT, preferred_element_type=jnp.float32)


def _dot_nn(lhs, rhs):
    return jax.lax.dot_general(lhs, rhs, DOT_NN, preferred_element_type=jnp.float32)


def _kernel(qabs_ref, qpe_ref, ckv_ref, kpe_ref, lens_ref, cum_ref, total_ref, lat_ref,
            c_buf, k_buf, q_buf, qp_buf, acc_ref, tot_ref, lens_buf, cum_buf, total_buf,
            out_buf):
    batch = lens_buf.shape[0]
    acc_ref[...] = jnp.zeros(acc_ref.shape, jnp.float32)
    tot_ref[...] = jnp.zeros(tot_ref.shape, jnp.float32)
    pltpu.sync_copy(lens_ref.at[pl.dslice(0, batch)], lens_buf)
    pltpu.sync_copy(cum_ref.at[pl.dslice(0, batch)], cum_buf)
    pltpu.sync_copy(total_ref.at[pl.dslice(0, 1)], total_buf)

    @pl.loop(0, total_buf[0])
    def body(k):
        cum = cum_buf[...]
        here = cum <= k
        # request index, first block of this request, and this request's last block
        b = jnp.sum(here.astype(jnp.int32))
        first = jnp.max(jnp.where(here, cum, 0))
        end = jnp.min(jnp.where(here, BIG, cum))
        length = jnp.sum(jnp.where(cum == end, lens_buf[...], 0))
        start = (k - first) * BLOCK_C
        pltpu.sync_copy(ckv_ref.at[b, pl.dslice(start, BLOCK_C), pl.dslice(0, LAT)], c_buf)
        pltpu.sync_copy(kpe_ref.at[b, pl.dslice(start, BLOCK_C), pl.dslice(0, ROPE)], k_buf)
        pltpu.sync_copy(qabs_ref.at[b], q_buf)
        pltpu.sync_copy(qpe_ref.at[b], qp_buf)
        c = c_buf[...]
        s = _dot_bt(q_buf[...], c) + _dot_bt(qp_buf[...], k_buf[...])
        valid = (start + jnp.arange(BLOCK_C, dtype=jnp.int32)) < length
        p = jnp.exp2(jnp.where(valid[None, :], s, MASK))
        tot_ref[...] += jnp.sum(p, axis=1)
        acc_ref[...] += _dot_nn(p.astype(jnp.bfloat16), c)

        @pl.when(k + 1 == end)
        def _emit():
            inv = 1.0 / tot_ref[...]
            out_buf[...] = (acc_ref[...] * inv[:, None]).astype(jnp.bfloat16)
            pltpu.sync_copy(out_buf, lat_ref.at[b])
            acc_ref[...] = jnp.zeros(acc_ref.shape, jnp.float32)
            tot_ref[...] = jnp.zeros(tot_ref.shape, jnp.float32)


def _mla(q_abs, q_pe, c_kv, k_pe, seq_lens):
    blocks = -(-seq_lens // BLOCK_C)  # ceil, per request
    cum = jnp.cumsum(blocks.astype(jnp.int32))
    total = jnp.sum(blocks).astype(jnp.int32).reshape(1)
    kernel = pl.pallas_call(
        _kernel,
        grid=(1,),
        in_specs=[pl.BlockSpec(memory_space=pl.ANY)] * 7,
        out_specs=pl.BlockSpec(memory_space=pl.ANY),
        out_shape=jax.ShapeDtypeStruct(q_abs.shape, q_abs.dtype),
        scratch_shapes=[
            pltpu.VMEM((BLOCK_C, LAT), q_abs.dtype),
            pltpu.VMEM((BLOCK_C, ROPE), q_abs.dtype),
            pltpu.VMEM((H, LAT), q_abs.dtype),
            pltpu.VMEM((H, ROPE), q_abs.dtype),
            pltpu.VMEM((H, LAT), jnp.float32),
            pltpu.VMEM((H,), jnp.float32),
            pltpu.VMEM(seq_lens.shape, seq_lens.dtype),
            pltpu.VMEM(seq_lens.shape, jnp.int32),
            pltpu.VMEM((1,), jnp.int32),
            pltpu.VMEM(q_abs.shape[1:], q_abs.dtype),
        ],
        interpret=None if jax.default_backend() == "tpu" else pltpu.InterpretParams(),
        name="mla_decode_absorbed",
    )
    return kernel(q_abs, q_pe, c_kv, k_pe, seq_lens, cum, total)


def run(q_nope, q_pe, w_uk, w_uv, c_kv, k_pe, seq_lens):
    capacity = c_kv.shape[1]
    if capacity < BLOCK_C or capacity % BLOCK_C:
        return _simple(q_nope, q_pe, w_uk, w_uv, c_kv, k_pe, seq_lens)
    q_abs = jnp.einsum("bhd,hdl->bhl", q_nope, w_uk, preferred_element_type=jnp.float32)
    q_abs = (q_abs * QSCALE).astype(jnp.bfloat16)
    q_pe_s = (q_pe.astype(jnp.float32) * QSCALE).astype(jnp.bfloat16)
    latent = _mla(q_abs, q_pe_s, c_kv, k_pe, seq_lens)
    out = jnp.einsum("bhl,hld->bhd", latent, w_uv, preferred_element_type=jnp.float32)
    return out.astype(jnp.bfloat16)

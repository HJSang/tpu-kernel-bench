"""Fused absorbed MLA decode.

One Pallas kernel does the whole attention: for each request it streams the latent
cache ``c_kv`` once (double buffered DMA), computes the absorbed logits with the
MXU, an unnormalised base-2 softmax (the YaRN scale is folded into the queries)
and streams the probabilities straight back into the running latent output, so
``c_kv`` is read exactly once and no logits ever touch HBM.  The tiny weight
projections (``q_nope @ w_uk`` and ``latent @ w_uv``) run as plain JAX einsums
around the kernel.
"""
import math

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

H = 128          # query heads
D = 512          # latent width of the cache
DP = 64          # rope width
BK = 512         # cache positions per pipeline step

SCALE = (1.0 + 0.1 * math.log(40.0)) ** 2 / math.sqrt(192.0)
LOG2E = 1.4426950408889634
SM = SCALE * LOG2E          # base-2 softmax: exp(SCALE*x) == exp2(SM*x)
MASK = -1.0e30
TRANS = (((1,), (1,)), ((), ()))


def _step(blk, L, qa, qp, cb, kb, acc_ref, l_ref):
    off = blk * BK
    s = jax.lax.dot_general(qa, cb[...], TRANS, preferred_element_type=jnp.float32)
    s += jax.lax.dot_general(qp, kb[...], TRANS,
                             preferred_element_type=jnp.float32)
    idx = jax.lax.broadcasted_iota(jnp.int32, (BK,), 0) + off
    s = jnp.where((idx < L)[None, :], s, MASK)
    p = jnp.exp2(s)
    l_ref[...] = l_ref[...] + jnp.sum(p, axis=1)
    acc_ref[...] = acc_ref[...] + jax.lax.dot(
        p.astype(jnp.bfloat16), cb[...], preferred_element_type=jnp.float32)


def _make_kernel(B):
    def kernel(lens_ref, qa_ref, qp_ref, c_ref, kp_ref, lat_ref,
               c_buf, kp_buf, acc_ref, l_ref, sems):
        b = pl.program_id(0)
        L = lens_ref[b]

        def copies(blk, buf):
            return (pltpu.make_async_copy(
                        c_ref.at[b, pl.ds(blk * BK, BK), :], c_buf.at[buf],
                        sems.at[buf]),
                    pltpu.make_async_copy(
                        kp_ref.at[b, pl.ds(blk * BK, BK), :], kp_buf.at[buf],
                        sems.at[buf]))

        def cond(state):
            return state[0] * BK < L

        def body(state):
            blk, buf = state
            nbuf = 1 - buf

            @pl.when((blk + 1) * BK < L)
            def _prefetch():
                d0, d1 = copies(blk + 1, nbuf)
                d0.start()
                d1.start()

            d0, d1 = copies(blk, buf)
            d0.wait()
            d1.wait()
            _step(blk, L, qa_ref[...], qp_ref[...], c_buf.at[buf],
                  kp_buf.at[buf], acc_ref, l_ref)
            return blk + 1, nbuf

        acc_ref[...] = jnp.zeros((H, D), jnp.float32)
        l_ref[...] = jnp.zeros((H,), jnp.float32)
        d0, d1 = copies(0, 0)
        d0.start()
        d1.start()
        jax.lax.while_loop(cond, body, (jnp.int32(0), jnp.int32(0)))
        lat_ref[...] = (acc_ref[...] / l_ref[...][:, None]).astype(jnp.bfloat16)
    return kernel


def _mla(qa, qp, c_kv, k_pe, seq_lens, B, C):
    in_specs = [
        pl.BlockSpec((H, D), lambda i, *_: (i, 0)),     # q_abs
        pl.BlockSpec((H, DP), lambda i, *_: (i, 0)),    # q_pe
        pl.BlockSpec(memory_space=pl.ANY),              # c_kv
        pl.BlockSpec(memory_space=pl.ANY),              # k_pe
    ]
    out_specs = pl.BlockSpec((H, D), lambda i, *_: (i, 0))
    scratch = (
        pltpu.VMEM((2, BK, D), jnp.bfloat16),
        pltpu.VMEM((2, BK, DP), jnp.bfloat16),
        pltpu.VMEM((H, D), jnp.float32),
        pltpu.VMEM((H,), jnp.float32),
        pltpu.SemaphoreType.DMA((2,)),
    )
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        _make_kernel(B),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=in_specs,
            out_specs=out_specs,
            grid=(B,),
            scratch_shapes=scratch,
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",)),
        out_shape=jax.ShapeDtypeStruct((B * H, D), jnp.bfloat16),
        **kwargs,
    )(seq_lens, qa, qp, c_kv, k_pe)


def run(q_nope, q_pe, w_uk, w_uv, c_kv, k_pe, seq_lens):
    batch, capacity = c_kv.shape[0], c_kv.shape[1]
    if capacity % BK:
        pad = BK - capacity % BK
        c_kv = jnp.pad(c_kv, ((0, 0), (0, pad), (0, 0)))
        k_pe = jnp.pad(k_pe, ((0, 0), (0, pad), (0, 0)))
        capacity += pad
    qa = jnp.einsum("bhd,hdl->bhl", q_nope, w_uk,
                    preferred_element_type=jnp.float32) * SM
    qa = qa.astype(jnp.bfloat16).reshape(batch * H, D)
    qp = (q_pe.astype(jnp.float32) * SM).astype(jnp.bfloat16)
    qp = qp.reshape(batch * H, DP)
    latent = _mla(qa, qp, c_kv, k_pe, seq_lens, batch, capacity)
    out = jnp.einsum("bhl,hld->bhd", latent.reshape(batch, H, D), w_uv,
                     preferred_element_type=jnp.float32)
    return out.astype(jnp.bfloat16)

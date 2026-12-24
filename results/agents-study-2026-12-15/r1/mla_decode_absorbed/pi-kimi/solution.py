import functools
import math

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


SCALE = (1.0 + 0.1 * math.log(40.0)) ** 2 / math.sqrt(192.0)


def _attention_kernel(lengths_ref, q_ref, q_pe_ref, c_ref, k_ref, out_ref,
                      c_bufs, k_bufs, c_sems, k_sems, *, block_k):
    b = pl.program_id(0)
    q = q_ref[...]
    q_pe = q_pe_ref[...]
    length = lengths_ref[b].astype(jnp.int32)
    cols = lax.broadcasted_iota(jnp.int32, (128, block_k), 1)

    def copies(start, buf):
        return (
            pltpu.make_async_copy(
                c_ref.at[b, pl.ds(start, block_k), :], c_bufs.at[buf],
                c_sems.at[buf]),
            pltpu.make_async_copy(
                k_ref.at[b, pl.ds(start, block_k), :], k_bufs.at[buf],
                k_sems.at[buf]))

    c_copy, k_copy = copies(0, 0)
    c_copy.start()
    k_copy.start()

    def body(i, state):
        m, l, acc = state
        start = i * block_k
        buf = i % 2
        c_copy, k_copy = copies(start, buf)
        c_copy.wait()
        k_copy.wait()

        @pl.when(start + block_k < length)
        def prefetch():
            next_c, next_k = copies(start + block_k, 1 - buf)
            next_c.start()
            next_k.start()

        c = c_bufs[buf]
        k = k_bufs[buf]
        logits = jnp.einsum("hl,sl->hs", q, c,
                            preferred_element_type=jnp.float32)
        logits += jnp.einsum("hr,sr->hs", q_pe, k,
                             preferred_element_type=jnp.float32)
        visible = start + cols < length
        logits = jnp.where(visible, logits, -jnp.inf)
        block_m = jnp.max(logits, axis=1)
        new_m = jnp.maximum(m, block_m)
        alpha = jnp.exp(m - new_m)
        p = jnp.exp(logits - new_m[:, None])
        new_l = alpha * l + jnp.sum(p, axis=1)
        acc = alpha[:, None] * acc + jnp.einsum(
            "hs,sl->hl", p.astype(jnp.bfloat16), c,
            preferred_element_type=jnp.float32)
        return new_m, new_l, acc

    m = jnp.full((128,), -jnp.inf, jnp.float32)
    l = jnp.zeros((128,), jnp.float32)
    acc = jnp.zeros((128, 512), jnp.float32)
    m, l, acc = lax.fori_loop(0, pl.cdiv(length, block_k), body, (m, l, acc))
    out_ref[...] = (acc * (1.0 / l)[:, None]).astype(jnp.bfloat16)


def _attention(q, q_pe, c, k, lengths, block_k):
    batch, capacity = c.shape[:2]
    kernel = pl.pallas_call(
        functools.partial(_attention_kernel, block_k=block_k),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[
                pl.BlockSpec((None, 128, 512), lambda b, *_: (b, 0, 0)),
                pl.BlockSpec((None, 128, 64), lambda b, *_: (b, 0, 0)),
                pl.BlockSpec(memory_space=pl.ANY),
                pl.BlockSpec(memory_space=pl.ANY),
            ],
            out_specs=pl.BlockSpec((None, 128, 512), lambda b, *_: (b, 0, 0)),
            grid=(batch,),
            scratch_shapes=(
                pltpu.VMEM((2, block_k, 512), jnp.bfloat16),
                pltpu.VMEM((2, block_k, 64), jnp.bfloat16),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((2,)),
            ),
        ),
        out_shape=jax.ShapeDtypeStruct((batch, 128, 512), jnp.bfloat16),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",)),
        interpret=(jax.default_backend() != "tpu"),
    )
    return kernel(lengths, q, q_pe, c, k)


def _dot(spec, a, b):
    return jnp.einsum(spec, a, b, preferred_element_type=jnp.float32)


def run(q_nope, q_pe, w_uk, w_uv, c_kv, k_pe, seq_lens):
    q_abs = (_dot("bhd,hdl->bhl", q_nope, w_uk) * SCALE).astype(jnp.bfloat16)
    q_pe = (q_pe.astype(jnp.float32) * SCALE).astype(jnp.bfloat16)
    block_k = 64 if c_kv.shape[1] == 64 else 512
    latent = _attention(q_abs, q_pe, c_kv, k_pe, seq_lens, block_k)
    return _dot("bhl,hld->bhd", latent, w_uv).astype(jnp.bfloat16)

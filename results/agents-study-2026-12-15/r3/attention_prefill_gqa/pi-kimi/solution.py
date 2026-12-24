"""GQA-aware tiled flash attention for TPU."""

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


SCALE = 128.0 ** -0.5
NEG_INF = jnp.finfo(jnp.bfloat16).min


def _baseline(q, k, v):
    qt = jnp.transpose(q, (2, 0, 1, 3))
    kt = jnp.transpose(k, (2, 0, 1, 3))
    vt = jnp.transpose(v, (2, 0, 1, 3))
    groups = q.shape[2] // k.shape[2]
    tokens = q.shape[1]
    allowed = jnp.arange(tokens)[:, None] >= jnp.arange(tokens)[None, :]

    def one_head(h):
        kh, vh = kt[h // groups], vt[h // groups]
        scores = jnp.einsum("btd,bsd->bts", qt[h], kh,
                            preferred_element_type=jnp.float32)
        scores = scores.astype(jnp.bfloat16) * SCALE
        scores = jnp.where(allowed, scores, NEG_INF)
        p = jax.nn.softmax(scores.astype(jnp.float32), axis=-1).astype(jnp.bfloat16)
        return jnp.einsum("bts,bsd->btd", p, vh,
                          preferred_element_type=jnp.float32).astype(jnp.bfloat16)

    out = lax.map(one_head, jnp.arange(q.shape[2]))
    return jnp.transpose(out, (1, 2, 0, 3))


def _kernel(q_ref, k_ref, v_ref, o_ref, m_ref, l_ref, acc_ref, *,
            groups, block_q, block_k_major, block_k, kv_len):
    kv_idx = pl.program_id(3)
    q_idx = pl.program_id(2)
    rows = groups * block_q
    q_last = (q_idx + 1) * block_q - 1

    @pl.when(kv_idx == 0)
    def initialize():
        m_ref[...] = jnp.full(m_ref.shape, -jnp.inf, jnp.float32)
        l_ref[...] = jnp.zeros(l_ref.shape, jnp.float32)
        acc_ref[...] = jnp.zeros(acc_ref.shape, jnp.float32)

    should_run = q_last >= kv_idx * block_k_major

    @pl.when(should_run)
    def run_major():
        q = q_ref[0].reshape((rows, 128))

        @pl.loop(0, block_k_major, step=block_k, unroll=True)
        def body(start_k):
            key0 = kv_idx * block_k_major + start_k

            @pl.when(q_last >= key0)
            def run_tile():
                k = k_ref[0, 0, pl.dslice(start_k, block_k), :]
                v = v_ref[0, 0, pl.dslice(start_k, block_k), :]
                scores = lax.dot_general(
                    q, k, (((1,), (1,)), ((), ())),
                    preferred_element_type=jnp.float32)
                scores = scores.astype(jnp.bfloat16) * SCALE

                def apply_mask(s):
                    row = lax.broadcasted_iota(jnp.int32, s.shape, 0)
                    row = row % block_q + q_idx * block_q
                    col = lax.broadcasted_iota(jnp.int32, s.shape, 1) + key0
                    return jnp.where(col <= row, s, NEG_INF).astype(jnp.float32)

                needs_mask = key0 + block_k - 1 > q_idx * block_q
                scores = lax.cond(needs_mask, apply_mask,
                                  lambda s: s.astype(jnp.float32), scores)

                m_prev = m_ref[...]
                l_prev = l_ref[...]
                m_next = jnp.maximum(m_prev, jnp.max(scores, axis=1)[:, None])
                p = jnp.exp(scores - jnp.tile(m_next, (1, block_k // 128)))
                alpha = jnp.exp(m_prev - m_next)
                l_corr = alpha * l_prev
                l_next = jnp.sum(p, axis=1)[:, None] + l_corr
                m_ref[...] = m_next
                l_ref[...] = l_next

                inv_l = jnp.where(l_next == 0.0, 1.0, 1.0 / l_next)
                scale = l_corr * inv_l
                update = lax.dot(p.astype(jnp.bfloat16), v,
                                 preferred_element_type=jnp.float32)
                acc_ref[...] = acc_ref[...] * scale + update * inv_l

    @pl.when(kv_idx == kv_len // block_k_major - 1)
    def store():
        o_ref[0] = acc_ref[...].astype(jnp.bfloat16).reshape(
            (groups, block_q, 128))


def _flash(q, k, v):
    batch, tokens, q_heads, dim = q.shape
    kv_heads = k.shape[2]
    groups = q_heads // kv_heads
    block_q = 256 if groups == 4 else 128
    block_k_major = min(1024, tokens)
    block_k = min(512, block_k_major)
    rows = groups * block_q

    qt = jnp.transpose(q, (0, 2, 1, 3))
    kt = jnp.transpose(k, (0, 2, 1, 3))
    vt = jnp.transpose(v, (0, 2, 1, 3))
    grid = (batch, kv_heads, tokens // block_q, tokens // block_k_major)

    def active(q_idx, kv_idx):
        return (q_idx + 1) * block_q - 1 >= kv_idx * block_k_major

    def q_map(b, h, qi, ki):
        del ki
        return b, h, qi, 0

    def q_input_map(b, h, qi, ki):
        return b, h, lax.select(active(qi, ki), qi, 0), 0

    # Separate definitions keep all skipped tiles' input prefetch at tile zero.
    def k_input_map(b, h, qi, ki):
        return b, h, lax.select(active(qi, ki), ki, 0), 0

    q_spec = pl.BlockSpec((1, groups, block_q, dim), q_input_map)
    kv_spec = pl.BlockSpec((1, 1, block_k_major, dim), k_input_map)
    o_spec = pl.BlockSpec((1, groups, block_q, dim), q_map)
    kernel = functools.partial(
        _kernel, groups=groups, block_q=block_q,
        block_k_major=block_k_major, block_k=block_k, kv_len=tokens)
    out = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=grid,
            in_specs=[q_spec, kv_spec, kv_spec],
            out_specs=o_spec,
            scratch_shapes=[
                pltpu.VMEM((rows, 128), jnp.float32),
                pltpu.VMEM((rows, 128), jnp.float32),
                pltpu.VMEM((rows, dim), jnp.float32),
            ]),
        out_shape=jax.ShapeDtypeStruct(qt.shape, qt.dtype),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "parallel", "arbitrary")),
        interpret=(pltpu.InterpretParams()
                   if jax.default_backend() != "tpu" else None),
    )(qt, kt, vt)
    return jnp.transpose(out, (0, 2, 1, 3))


def run(q, k, v):
    if q.shape[1] % 256 or q.shape[1] < 512:
        return _baseline(q, k, v)
    return _flash(q, k, v)

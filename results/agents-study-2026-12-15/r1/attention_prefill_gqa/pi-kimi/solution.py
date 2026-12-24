import functools
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

SCALE = 128.0 ** -0.5
MASK_VALUE = -0.7 * float(jnp.finfo(jnp.float32).max)


def _reference(q, k, v):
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
        scores = jnp.where(allowed, scores, jnp.finfo(jnp.bfloat16).min)
        p = jax.nn.softmax(scores.astype(jnp.float32), axis=-1).astype(jnp.bfloat16)
        return jnp.einsum("bts,bsd->btd", p, vh,
                          preferred_element_type=jnp.float32).astype(jnp.bfloat16)

    out = jax.lax.map(one_head, jnp.arange(q.shape[2]))
    return jnp.transpose(out, (1, 2, 0, 3))


def _kernel(q_ref, k_ref, v_ref, o_ref, m_scratch, l_scratch, acc_scratch,
            *, block_k, kv_len):
    groups, block_q, dim = q_ref.shape[1:]
    block_k_major = k_ref.shape[2]
    q_idx = pl.program_id(2)
    kv_idx = pl.program_id(3)

    @pl.when(kv_idx == 0)
    def initialize():
        m_scratch[...] = jnp.full(m_scratch.shape, -jnp.inf, jnp.float32)
        l_scratch[...] = jnp.zeros(l_scratch.shape, jnp.float32)
        acc_scratch[...] = jnp.zeros(acc_scratch.shape, jnp.float32)

    should_run = ((q_idx + 1) * block_q - 1) >= (kv_idx * block_k_major)

    @pl.when(should_run)
    def attend():
        @pl.loop(0, block_k_major, step=block_k, unroll=True)
        def body(start_k):
            m_prev = m_scratch[...]
            l_prev = l_scratch[...]
            q = q_ref[0].reshape((groups * block_q, dim))
            k = k_ref[0, 0, pl.dslice(start_k, block_k), :]
            s = jax.lax.dot(q, k.T, preferred_element_type=jnp.float32)
            s = s.reshape((groups, block_q, block_k)) * SCALE

            rows = jax.lax.broadcasted_iota(jnp.int32, s.shape, 1)
            cols = jax.lax.broadcasted_iota(jnp.int32, s.shape, 2)
            rows += q_idx * block_q
            cols += kv_idx * block_k_major + start_k
            s += jnp.where(cols <= rows, 0.0, MASK_VALUE)

            m_curr = jnp.max(s, axis=2)[:, :, None]
            m_next = jnp.maximum(m_prev, m_curr)
            p = jnp.exp(s - jnp.tile(m_next, (1, 1, block_k // 128)))
            alpha = jnp.exp(m_prev - m_next)
            l_corr = alpha * l_prev
            l_next = jnp.sum(p, axis=2)[:, :, None] + l_corr
            l_scratch[...] = l_next
            m_scratch[...] = m_next
            acc_scratch[...] *= alpha
            v = v_ref[0, 0, pl.dslice(start_k, block_k), :]
            pv = jax.lax.dot(
                p.astype(jnp.bfloat16).reshape((groups * block_q, block_k)),
                v, preferred_element_type=jnp.float32)
            acc_scratch[...] += pv.reshape((groups, block_q, dim))

    @pl.when(kv_idx == kv_len // block_k_major - 1)
    def store():
        o_ref[0] = (acc_scratch[...] / l_scratch[...]).astype(jnp.bfloat16)


def _flash(q, k, v, block_q, block_k_major=512, block_k=128):
    batch, tokens, heads, dim = q.shape
    kv_heads = k.shape[2]
    groups = heads // kv_heads
    q = jnp.transpose(q, (0, 2, 1, 3))
    k = jnp.transpose(k, (0, 2, 1, 3))
    v = jnp.transpose(v, (0, 2, 1, 3))
    grid = (batch, kv_heads, tokens // block_q, tokens // block_k_major)

    def q_map(b, h, qi, _):
        return b, h, qi, 0

    def kv_map(b, h, qi, ki):
        valid = ((qi + 1) * block_q - 1) >= (ki * block_k_major)
        return b, h, jax.lax.select(valid, ki, 0), 0

    q_spec = pl.BlockSpec((1, groups, block_q, dim), q_map)
    kv_spec = pl.BlockSpec((1, 1, block_k_major, dim), kv_map)
    scratch = [
        pltpu.VMEM((groups, block_q, 128), jnp.float32),
        pltpu.VMEM((groups, block_q, 128), jnp.float32),
        pltpu.VMEM((groups, block_q, dim), jnp.float32),
    ]
    kernel = functools.partial(_kernel, block_k=block_k, kv_len=tokens)
    out = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=grid,
            in_specs=[q_spec, kv_spec, kv_spec],
            out_specs=q_spec,
            scratch_shapes=scratch,
        ),
        out_shape=jax.ShapeDtypeStruct(q.shape, q.dtype),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "parallel", "arbitrary"),
            vmem_limit_bytes=64 * 1024 * 1024),
        interpret=None if jax.default_backend() == "tpu" else pltpu.InterpretParams(),
    )(q, k, v)
    return jnp.transpose(out, (0, 2, 1, 3))


def run(q, k, v):
    groups = q.shape[2] // k.shape[2]
    block_q = 2048 // groups
    if q.shape[1] % block_q == 0:
        return _flash(q, k, v, block_q)
    return _reference(q, k, v)

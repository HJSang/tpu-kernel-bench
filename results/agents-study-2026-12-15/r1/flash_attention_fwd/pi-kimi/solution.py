import functools
import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _kernel(q_ref, k_ref, v_ref, o_ref, m_ref, l_ref, acc_ref,
            *, block, seq, scale):
    kv_idx = pl.program_id(3)
    q_idx = pl.program_id(2)

    @pl.when(kv_idx == 0)
    def initialize():
        m_ref[...] = jnp.full((block, 128), -jnp.inf, jnp.float32)
        l_ref[...] = jnp.zeros((block, 128), jnp.float32)
        acc_ref[...] = jnp.zeros((block, 128), jnp.float32)

    @pl.when(kv_idx <= q_idx)
    def accumulate():
        q = q_ref[0, 0]
        k = k_ref[0, 0]
        v = v_ref[0, 0]
        s = lax.dot_general(q, k, (((1,), (1,)), ((), ())),
                            preferred_element_type=jnp.float32)
        s = s * scale

        def apply_mask(x):
            rows = lax.broadcasted_iota(jnp.int32, (block, block), 0)
            cols = lax.broadcasted_iota(jnp.int32, (block, block), 1)
            return jnp.where(cols <= rows, x, -0.7 * jnp.finfo(jnp.float32).max)

        s = lax.cond(kv_idx == q_idx, apply_mask, lambda x: x, s)

        m_prev = m_ref[...]
        l_prev = l_ref[...]
        m_curr = jnp.max(s, axis=1)[:, None]
        m_next = jnp.maximum(m_prev, m_curr)
        repeats = block // 128
        p = jnp.exp(s - jnp.tile(m_next, (1, repeats)))
        alpha = jnp.exp(m_prev - m_next)
        l_next = alpha * l_prev + jnp.sum(p, axis=1)[:, None]
        acc_ref[...] = alpha * acc_ref[...] + lax.dot(
            p.astype(v.dtype), v, preferred_element_type=jnp.float32)
        m_ref[...] = m_next
        l_ref[...] = l_next

    @pl.when(kv_idx == seq // block - 1)
    def store():
        o_ref[0, 0] = (acc_ref[...] / l_ref[...]).astype(o_ref.dtype)


def _attention(q, k, v, block):
    batch, heads, seq, dim = q.shape
    n = seq // block

    def q_map(b, h, qi, ki):
        return b, h, qi, 0

    def kv_map(b, h, qi, ki):
        return b, h, lax.select(ki <= qi, ki, 0), 0

    tile = pl.BlockSpec((1, 1, block, dim), q_map)
    kv_tile = pl.BlockSpec((1, 1, block, dim), kv_map)
    kernel = functools.partial(_kernel, block=block, seq=seq,
                               scale=dim ** -0.5)
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(batch, heads, n, n),
            in_specs=[tile, kv_tile, kv_tile],
            out_specs=tile,
            scratch_shapes=[
                pltpu.VMEM((block, 128), jnp.float32),
                pltpu.VMEM((block, 128), jnp.float32),
                pltpu.VMEM((block, 128), jnp.float32),
            ],
        ),
        out_shape=jax.ShapeDtypeStruct(q.shape, q.dtype),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "parallel", "arbitrary")
        ),
        **kwargs,
    )(q, k, v)


def _baseline(q, k, v):
    scale = q.shape[-1] ** -0.5
    logits = jnp.einsum("bhqd,bhkd->bhqk", q, k,
                        preferred_element_type=jnp.float32) * scale
    visible = jnp.tril(jnp.ones(logits.shape[-2:], bool))
    p = jax.nn.softmax(jnp.where(visible, logits, -jnp.inf), axis=-1)
    o = jnp.einsum("bhqk,bhkd->bhqd", p.astype(v.dtype), v,
                   preferred_element_type=jnp.float32)
    return o.astype(q.dtype)


def run(q, k, v):
    if q.shape[2] == 4096:
        return _attention(q, k, v, 256)
    return _baseline(q, k, v)
